# Управление воркерами convertor на удалённом worker-хосте (шаблон «только воркеры»).
#
# На хосте: Makefile, docker-compose.yml, .env (из .env.example); для GPU — ai.cuda.Dockerfile.
# Все параметры хоста - только в .env; набор воркеров - COMPOSE_PROFILES.
# `up` опирается на COMPOSE_PROFILES. Адресный pull/build допустим лишь
# для сервисов из уже разрешённой Compose-модели.
#
#   make check                 проверить .env и compose без запуска
#   make up                    pull + up -d, дождаться healthy
#   make update                свежие :latest (+ на GPU пересборка CUDA) и пересоздание изменившихся
#   make logs S=worker-data    логи одного сервиса
#
# Другой файл окружения (проверка вариантов): make check ENV_FILE=../tmp/x.env
# (относительный путь - от каталога, где выполняется make).

SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c
.ONESHELL:
.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

TEMPLATE_DIR := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
ENV_FILE ?= $(TEMPLATE_DIR)/.env
ENV_PATH := $(abspath $(ENV_FILE))
# S=<service> для logs/restart; пусто - все активные сервисы.
S ?=
TAIL ?= 200
# Сколько секунд `up --wait` ждёт healthy (первый старт AI скачивает модели лениво).
WAIT_TIMEOUT ?= 900

# Единственный источник настроек - файл окружения. Переменные из окружения оболочки
# перебили бы его молча (Compose ставит их выше --env-file), поэтому ключевые не передаём.
unexport COMPOSE_PROFILES COMPOSE_PROJECT_NAME COMPOSE_FILE COMPOSE_ENV_FILES
unexport WORKER_API_TOKEN HOST_NAME GATEWAY_WS_URL API_BASE_URL WS_CHUNKED_RESULT_UPLOAD IMAGE_NS

COMPOSE := docker compose --project-directory "$(TEMPLATE_DIR)" -f "$(TEMPLATE_DIR)/docker-compose.yml" --env-file "$(ENV_PATH)"

# Проверка Python внутри CUDA-контейнера: GPU виден torch, реальный CUDA-kernel
# исполняется (ловит "no kernel image" для старых архитектур вроде V100 sm_70),
# CTranslate2 (faster-whisper) видит устройство.
GPU_PY := import torch, ctranslate2; print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available()); assert torch.cuda.is_available(), "torch не видит GPU"; p = torch.cuda.get_device_properties(0); print("device", p.name, "sm_%d%d" % (p.major, p.minor), "arch_list", torch.cuda.get_arch_list()); x = torch.ones(256, 256, device="cuda"); print("matmul_sum", float((x @ x).sum())); print("ctranslate2_cuda_devices", ctranslate2.get_cuda_device_count())

# Общий пролог рецептов: вспомогательные функции и разобранная конфигурация Compose.
# `config` падает с сообщением Compose, если обязательная переменная пуста.
define LOAD
run() { printf '+ %s\n' "$$*" >&2; "$$@"; }
die() { printf 'ОШИБКА: %s\n' "$$*" >&2; exit 1; }
warn() { printf 'ПРЕДУПРЕЖДЕНИЕ: %s\n' "$$*" >&2; }
[ -f "$(ENV_PATH)" ] || die "нет файла $(ENV_PATH): скопируйте .env.example в .env и заполните"
json="$$($(COMPOSE) config --format json)"
services="$$($(COMPOSE) config --services)"
cfg() { printf '%s\n' "$$json" | grep -m1 -o "\"$$1\": \"[^\"]*\"" | cut -d'"' -f4 || true; }
has() { case $$'\n'"$$services"$$'\n' in *$$'\n'"$$1"$$'\n'*) return 0 ;; esac; return 1; }
# awk дочитывает вход до конца: ранний exit дал бы SIGPIPE у printf и сбой по pipefail.
svc_image() { printf '%s\n' "$$json" | awk -v s="    \"$$1\": {" 'done { next } $$0 == s { in_svc = 1; next } in_svc && /^      "image": / { split($$0, a, "\""); print a[4]; done = 1; next } in_svc && /^    }/ { done = 1 }'; }
endef

# Происхождение CUDA-образа = метки worker-ai-base (версия, ревизия). Передаётся
# build-аргументами при каждой команде, которая может собрать образ, чтобы
# повторный `up` давал тот же образ, а `make images` показывал версию кода.
define AI_PROVENANCE
if has worker-ai-cuda; then
  base="$$(cfg AI_BASE_IMAGE)"
  label() { local v; v="$$(docker image inspect --format "{{ index .Config.Labels \"$$1\" }}" "$$base" 2>/dev/null || true)"; [ "$$v" = "<no value>" ] && v=""; printf '%s' "$$v"; }
  export AI_CUDA_APP_VER="$$(label org.opencontainers.image.version)"
  export AI_CUDA_GIT_REVISION="$$(label org.opencontainers.image.revision)"
  export AI_CUDA_SOURCE_STATE="$$(label org.opencontainers.image.source-state)"
fi
endef

define VALIDATE_S
if [ -n "$(S)" ]; then has "$(S)" || die "сервис '$(S)' не активен; активные: $$(echo $$services)"; fi
endef

define CHECK_CUDA_DOCKERFILE
test -s "$(TEMPLATE_DIR)/ai.cuda.Dockerfile" || { echo "ОШИБКА: рядом с Compose нет ai.cuda.Dockerfile" >&2; exit 1; }
endef

.PHONY: help
help: ## Список целей
	@awk 'BEGIN { FS = ":.*## " } /^[a-zA-Z0-9_-]+:.*## / { printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2 }' "$(TEMPLATE_DIR)/Makefile"

.PHONY: check
check: ## Проверить .env и compose без запуска: config -q, обязательные переменные, итоговый набор сервисов
	@$(LOAD)
	printf 'docker compose %s, файл окружения %s\n' "$$(docker compose version --short 2>/dev/null || echo '?')" "$(ENV_PATH)"
	$(COMPOSE) config -q
	[ -n "$$services" ] || die "COMPOSE_PROFILES не включает ни одного сервиса (document,audio-video,audio-video-2,image,image2,data,ai,ai-cuda,telemetry)"
	project="$$(cfg name)"
	[[ "$$project" =~ ^[a-z0-9][a-z0-9_-]*$$ ]] || die "COMPOSE_PROJECT_NAME='$$project': только строчные буквы, цифры, '-' и '_'"
	case "$$project" in
	  *change*|*CHANGE*) die "COMPOSE_PROJECT_NAME='$$project' похож на плейсхолдер" ;;
	esac
	host="$$(cfg WORKER_HOST)"; [ -n "$$host" ] || host="$$(cfg HOST_NAME)"
	[[ "$$host" =~ ^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*$$ ]] && [ "$${#host}" -le 253 ] && [ "$$host" != unknown ] \
	  || die "HOST_NAME='$$host' невалиден: строчные буквы, цифры, '-', точки (DNS-имя); иначе воркер откажется стартовать"
	token="$$(cfg WORKER_API_TOKEN)"
	case "$$token" in *CHANGE*|*change*|*example*) die "WORKER_API_TOKEN похож на плейсхолдер" ;; esac
	gw="$$(cfg GATEWAY_WS_URL)"; [[ "$$gw" =~ ^wss?://[^/]+/ ]] || die "GATEWAY_WS_URL='$$gw': ожидается wss://<хост>/ws/worker/"
	if [ "$$(echo $$services)" != host-telemetry ]; then
	  [ "$$(cfg WS_CHUNKED_RESULT_UPLOAD)" = 1 ] || die "WS_CHUNKED_RESULT_UPLOAD должен быть 1 (gateway выдаёт задания только по протоколу v2)"
	  api="$$(cfg API_BASE_URL)"; [[ "$$api" =~ ^https?://[^/]+/?$$ ]] || die "API_BASE_URL='$$api': только схема и хост, без пути"
	fi
	while read -r slots; do
	  [[ "$$slots" =~ ^[1-9][0-9]*$$ ]] || die "*_WS_SLOTS='$$slots': нужно целое число >= 1"
	done < <(printf '%s\n' "$$json" | grep -o '"WS_SLOTS": "[^"]*"' | cut -d'"' -f4)
	ncpu="$$(nproc)"
	while read -r cpus; do
	  awk -v c="$$cpus" -v n="$$ncpu" 'BEGIN { exit !(c > 0 && c <= n) }' \
	    || die "лимит cpus=$$cpus больше числа ядер хоста ($$ncpu): уменьшите *_CPUS в .env"
	done < <(printf '%s\n' "$$json" | grep -oE '"cpus": "?[0-9.]+' | grep -oE '[0-9.]+$$')
	if has worker-ai-cuda; then
	  $(CHECK_CUDA_DOCKERFILE)
	  arch="$$(cfg CUDA_ARCH)"; torch_arch="$$(cfg TORCH_CUDA_ARCH)"
	  [[ "$$arch" =~ ^[0-9]{2,3}$$ ]] || die "профиль ai-cuda: задайте CUDA_ARCH (compute capability без точки, V100 = 70)"
	  [ "$$torch_arch" = "$${arch%?}.$${arch: -1}" ] || die "TORCH_CUDA_ARCH='$$torch_arch' не соответствует CUDA_ARCH=$$arch (ожидается $${arch%?}.$${arch: -1})"
	  has worker-ai && warn "включены и ai, и ai-cuda: на хосте будут два AI-воркера"
	fi
	perms="$$(stat -c '%a' "$(ENV_PATH)")"
	[[ "$$perms" =~ [0-7]00$$ ]] || warn "$(ENV_PATH) доступен группе/остальным (mode $$perms), в нём токен: chmod 600"
	printf 'OK: проект %s, хост %s\nСервисы:\n' "$$project" "$$host"
	printf '  %s\n' $$services

.PHONY: pull
pull: check ## Скачать образы активных профилей из Harbor (CUDA-образ не пуллится - собирается)
	@$(LOAD)
	run $(COMPOSE) pull

.PHONY: up
up: check ## pull + up -d, дождаться healthy (на GPU-хосте при необходимости собирает CUDA-образ)
	@$(LOAD)
	run $(COMPOSE) pull
	if has worker-ai-cuda; then
	  base="$$(cfg AI_BASE_IMAGE)"
	  docker image inspect "$$base" >/dev/null 2>&1 || run docker pull "$$base"
	fi
	$(AI_PROVENANCE)
	run $(COMPOSE) up -d --wait --wait-timeout $(WAIT_TIMEOUT)
	run $(COMPOSE) ps

.PHONY: update
update: check ## Свежие :latest (+ на GPU: свежий worker-ai-base и пересборка CUDA), пересоздать только изменившиеся
	@$(LOAD)
	# --policy always перебивает pull_policy: never у локальных образов.
	published=()
	for service in $$services; do
	  case "$$(svc_image "$$service")" in
	    */worker-libreoffice:latest|*/worker-ffmpeg:latest|*/worker-image:latest|*/worker-data:latest|*/worker-ai-cpu:latest|*/worker-host-telemetry:latest) published+=("$$service") ;;
	  esac
	done
	if (( $${#published[@]} )); then
	  run $(COMPOSE) pull --ignore-buildable --policy always "$${published[@]}"
	fi
	if has worker-ai-cuda; then
	  run docker pull "$$(cfg AI_BASE_IMAGE)"
	  $(AI_PROVENANCE)
	  run $(COMPOSE) build --pull worker-ai-cuda
	fi
	run $(COMPOSE) up -d --no-build --pull never --wait --wait-timeout $(WAIT_TIMEOUT)
	run $(COMPOSE) ps

.PHONY: build-ai-cuda
build-ai-cuda: check ## GPU: pull свежего worker-ai-base и пересборка CUDA-образа (CUDA_ARCH из .env), без перезапуска
	@$(LOAD)
	has worker-ai-cuda || die "профиль ai-cuda не включён в COMPOSE_PROFILES"
	run docker pull "$$(cfg AI_BASE_IMAGE)"
	$(AI_PROVENANCE)
	run $(COMPOSE) build --pull

.PHONY: down
down: ## Остановить и удалить контейнеры и сеть проекта (том с моделями AI сохраняется)
	@$(LOAD)
	run $(COMPOSE) down

.PHONY: stop
stop: ## Остановить контейнеры без удаления (все активные или S=<service>); запуск снова - make up
	@$(LOAD)
	$(VALIDATE_S)
	run $(COMPOSE) stop $(S)

.PHONY: run
run: ## Диагностика: одноразовый контейнер сервиса S=<service> с командой CMD="..." (--rm, без зависимостей)
	@$(LOAD)
	[ -n "$(S)" ] || die "задайте S=<service>"
	$(VALIDATE_S)
	run $(COMPOSE) run --rm --no-deps $(S) $(CMD)

.PHONY: images-dangling
images-dangling: ## Висячие (<none>) образы хоста: id, дата, размер - кандидаты для make rmi
	docker image ls --filter dangling=true --format '{{.ID}}  {{.CreatedSince}}  {{.Size}}'

.PHONY: rmi
rmi: ## Удалить образы IMAGES="<id|ref> ..." (используемые контейнерами Docker не удалит)
	@$(LOAD)
	[ -n "$(IMAGES)" ] || die "задайте IMAGES=\"<id|ref> ...\""
	run docker image rm $(IMAGES)

.PHONY: volume-rm
volume-rm: ## Удалить тома ЭТОГО проекта VOLUMES="<имя> ..." (только с префиксом COMPOSE_PROJECT_NAME-)
	@$(LOAD)
	[ -n "$(VOLUMES)" ] || die "задайте VOLUMES=\"<имя> ...\""
	project="$$(cfg name)"
	for v in $(VOLUMES); do
	  case "$$v" in "$$project"-*) ;; *) die "том '$$v' не принадлежит проекту $$project" ;; esac
	done
	run docker volume rm $(VOLUMES)

.PHONY: restart
restart: ## Перезапустить контейнеры (все активные или S=<service>)
	@$(LOAD)
	$(VALIDATE_S)
	run $(COMPOSE) restart $(S)

.PHONY: ps
ps: ## Состояние контейнеров проекта
	@$(LOAD)
	run $(COMPOSE) ps -a

.PHONY: logs
logs: ## Логи (follow): все или S=<service>, TAIL=<строк>
	@$(LOAD)
	$(VALIDATE_S)
	run $(COMPOSE) logs -f --tail=$(TAIL) $(S)

.PHONY: images
images: ## Образы запущенных контейнеров: id, дата сборки, версия/ревизия, digest; отметка, если тег новее контейнера
	@$(LOAD)
	ids="$$($(COMPOSE) ps -a -q)"
	[ -n "$$ids" ] || { echo "Контейнеров проекта нет"; exit 0; }
	for c in $$ids; do
	  IFS='|' read -r name ref img < <(docker inspect --format '{{.Name}}|{{.Config.Image}}|{{.Image}}' "$$c")
	  printf '%s  %s\n' "$${name#/}" "$$ref"
	  docker image inspect --format '    id={{.Id}}{{println}}    created={{.Created}}{{println}}    version={{index .Config.Labels "org.opencontainers.image.version"}} revision={{index .Config.Labels "org.opencontainers.image.revision"}}{{println}}    digest={{join .RepoDigests " "}}' "$$img"
	  tag_id="$$(docker image inspect --format '{{.Id}}' "$$ref" 2>/dev/null || true)"
	  if [ -n "$$tag_id" ] && [ "$$tag_id" != "$$img" ]; then
	    echo "    ВНИМАНИЕ: тег $$ref указывает на более новый образ $$tag_id - контейнер не пересоздан (make update)"
	  fi
	done

.PHONY: gpu-check
gpu-check: check ## GPU: CDI/runtime на хосте, nvidia-smi и CUDA-kernel внутри worker-ai-cuda
	@$(LOAD)
	has worker-ai-cuda || die "профиль ai-cuda не включён в COMPOSE_PROFILES"
	run docker info --format 'Docker {{.ServerVersion}}; runtimes: {{range $$k, $$v := .Runtimes}}{{$$k}} {{end}}; CDI spec dirs: {{json .CDISpecDirs}}'
	devices="$$(docker info --format '{{json .DiscoveredDevices}}' 2>/dev/null || true)"
	echo "Discovered devices: $${devices:-недоступно в этой версии Docker}"
	image="$$(svc_image worker-ai-cuda)"
	if [ -n "$$($(COMPOSE) ps -q --status running worker-ai-cuda)" ]; then
	  in_gpu() { run $(COMPOSE) exec -T worker-ai-cuda "$$@"; }
	else
	  docker image inspect "$$image" >/dev/null 2>&1 || die "образ $$image ещё не собран: make build-ai-cuda"
	  $(AI_PROVENANCE)
	  in_gpu() { run $(COMPOSE) run --rm --no-deps -T worker-ai-cuda "$$@"; }
	fi
	in_gpu nvidia-smi
	in_gpu python3 -c '$(GPU_PY)'

.PHONY: cuda-dockerfile-check
cuda-dockerfile-check: ## Проверить наличие файла для локальной CUDA-сборки
	@$(CHECK_CUDA_DOCKERFILE)
