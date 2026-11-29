FROM python:3.12-slim-bookworm

# Stockfish 18 – офіційна Linux-збірка (в apt щонайвище 17; бюджет 60 000 вузлів підібрано під 18).
# SHA256 – для варіанта avx2. Для іншого варіанта (напр. x86-64-sse41-popcnt) треба змінити обидва ARG.
ARG SF_TAR=stockfish-ubuntu-x86-64-avx2
ARG SF_SHA256=536c0c2c0cf06450df0bfb5e876ef0d3119950703a8f143627f990c7b5417964
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && curl -fsSL -o /tmp/sf.tar \
      "https://github.com/official-stockfish/Stockfish/releases/download/sf_18/${SF_TAR}.tar" \
 && echo "${SF_SHA256}  /tmp/sf.tar" | sha256sum -c - \
 && tar -xf /tmp/sf.tar -C /tmp \
 && install -m 0755 "/tmp/stockfish/${SF_TAR}" /usr/local/bin/stockfish \
 && rm -rf /tmp/sf.tar /tmp/stockfish /var/lib/apt/lists/* \
 && printf 'uci\nquit\n' | stockfish | grep -m1 "Stockfish 18"

COPY requirements-deploy.txt /tmp/requirements-deploy.txt
RUN pip install --no-cache-dir -r /tmp/requirements-deploy.txt

# Hugging Face запускає контейнер від користувача з UID 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    STOCKFISH_PATH=/usr/local/bin/stockfish \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app
COPY --chown=user . .

EXPOSE 8501
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.fileWatcherType=none", \
     "--server.enableXsrfProtection=false", \
     "--browser.gatherUsageStats=false"]
