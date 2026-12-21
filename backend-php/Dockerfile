# PHP API on Apache. Built from this folder; compose.yaml passes ../model as the "model" context:
#   docker compose build php-backend
FROM composer:2 AS vendor
WORKDIR /app
COPY composer.json composer.lock ./
RUN composer install --no-dev --no-interaction --no-progress --optimize-autoloader --ignore-platform-reqs

FROM php:8.3-apache
RUN docker-php-ext-install -j2 pdo_mysql \
 && mv "$PHP_INI_DIR/php.ini-production" "$PHP_INI_DIR/php.ini" \
 && echo 'expose_php = Off' > "$PHP_INI_DIR/conf.d/app.ini"
COPY apache.conf /etc/apache2/sites-available/000-default.conf
RUN sed -i '/^Listen/d' /etc/apache2/ports.conf
WORKDIR /app/backend-php
COPY --from=model lr_model.json /app/model/lr_model.json
COPY . .
COPY --from=vendor /app/vendor ./vendor
ENV LR_MODEL=/app/model/lr_model.json
USER www-data
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=6 \
  CMD curl -fsS http://127.0.0.1:8080/health >/dev/null || exit 1
CMD ["sh", "-c", "php bin/migrate.php && exec apache2-foreground"]
