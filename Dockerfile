FROM python:3.12-slim

ARG GIT_COMMIT=unversioned

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp \
    ORR_ROOT=/srv \
    ORR_CODE_VERSION=$GIT_COMMIT

WORKDIR /srv

RUN apt-get update && apt-get install -y --no-install-recommends fonts-liberation && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --requirement requirements.txt

COPY orr_agent ./orr_agent
COPY app.py chainlit.md ./
COPY public ./public

RUN chainlit init \
    && sed -i \
        -e 's/^name = .*/name = "ORR Design Agent"/' \
        -e 's/^cot = .*/cot = "hidden"/' \
        -e 's/^# default_theme = .*/default_theme = "light"/' \
        -e 's/^# language = .*/language = "en-US"/' \
        -e 's|^# custom_css = .*|custom_css = "/public/custom.css"|' \
        -e 's|^# custom_js = .*|custom_js = "/public/light-theme.js"|' \
        -e 's|^logo_file_url = .*|logo_file_url = "/public/logo_light.png"|' \
        -e 's|^default_avatar_file_url = .*|default_avatar_file_url = "/public/avatar.png"|' \
        .chainlit/config.toml \
    && useradd --uid 1000 --no-create-home orr \
    && mkdir -p .files \
    && chown -R orr:orr /srv

USER orr

EXPOSE 8000

CMD ["chainlit", "run", "app.py", "--headless", "--host", "0.0.0.0", "--port", "8000"]
