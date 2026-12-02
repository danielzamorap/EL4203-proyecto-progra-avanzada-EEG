# numpy 2.5.4 necesita Python 3.12 o superior.
FROM python:3.14-slim

WORKDIR /app

# Matplotlib sin ventanas (no hay pantalla).
ENV MPLBACKEND=Agg
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
# Se usa la versión de PyTorch para CPU, pues el contenedor no usa la GPU.
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "src/main.py"]
