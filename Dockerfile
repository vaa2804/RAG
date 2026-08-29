# Используем официальный образ PostgreSQL 17
FROM postgres:17

# Устанавливаем пакет с расширением pgvector
RUN apt-get update && apt-get install -y postgresql-17-pgvector