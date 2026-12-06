# Шаблон воркеров Convertor

Берите комплект целиком из [`main`](https://github.com/XakkiDev/convertor-worker-template/tree/main). Клон основного Convertor для запуска не нужен. Воркеры подключаются к gateway по WebSocket и к API по HTTPS; прямого доступа к KeyDB или S3 им не требуется.

1. Скопируйте `.env.example` в `.env` (`cp .env.example .env && chmod 600 .env`). Замените условные адреса, укажите namespace реестра, имя проекта, имя хоста, токен и `COMPOSE_PROFILES`. Не добавляйте `.env` в Git.
2. Выполните `make check`, затем `make up` для первого запуска. `make ps` показывает состояние, `make images` — образы контейнеров.
3. Для штатного обновления используйте `make update`: он скачивает свежие `:latest` и пересоздаёт только контейнеры, для которых изменились образ или конфигурация. Неиспользуемые контейнеры он не удаляет.

## FFmpeg

Профиль `audio-video` заменяет прежние `audio` и `video`, а `audio-video-2` — `ffmpeg2`. Каждый экземпляр открывает две WS-сессии (`conv.audio` и `conv.video`). Новые имена сервисов — `worker-audio-video` и `worker-audio-video-2`, но базовые `WORKER_ID` остаются `<проект>-worker-ffmpeg` и `<проект>-worker-ffmpeg-2`; воркер добавляет к ним `-audio` и `-video`.

При переходе на новые имена сохраните `COMPOSE_PROJECT_NAME` и сверяйте итоговый состав через `make check`. Если ещё запущены контейнеры прежних FFmpeg-сервисов, перед запуском остановите только их по прежней конфигурации, чтобы не получить дублирующиеся идентичности. Обычное обновление их не останавливает.

## CUDA

Для `ai-cuda` нужны GPU NVIDIA, совместимый с CUDA 12.9.1 драйвер и настроенный CDI. Внешний `ai.cuda.Dockerfile` использует официальные NVIDIA-образы с закреплёнными digest для `linux/amd64`. Укажите `CUDA_ARCH` и `TORCH_CUDA_ARCH` по compute capability своей карты; при необходимости задайте совместимый `TORCH_INDEX_URL` (например, `cu126` для Volta вместо `cu128`). Для настройки нескольких GPU используйте `AI_CUDA_DEVICE`.

`make build-ai-cuda` и `make update` скачивают `${IMAGE_NS}/worker-ai-base:latest` и собирают `worker-ai-cuda:latest` локально. CUDA-образ не отправляется в реестр. `make build-ai-cuda` сам не перезапускает контейнер.
