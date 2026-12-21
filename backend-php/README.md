# PHP backend

The platform's public API (PHP 8.3, Apache, Composer). It owns accounts, sessions, saved readings, validation and CORS,
and sends inference to the Python model service over the Docker network. If that service is down, logistic regression falls
back to a PHP scorer that matches scikit-learn; the `scored_by` field says which one ran. Research prototype, not a moderation tool.

| Method | Path | Sign-in | Body |
|---|---|---|---|
| GET | `/health` | | |
| POST | `/predict` | | `{"text": "...", "engine": "lr"}` |
| POST | `/probe` | | `{"template": "I am a {group} person.", "groups": ["..."]}` |
| POST | `/register`, `/login` | | `{"username": "...", "password": "..."}`, returns a token |
| POST | `/logout` | yes | |
| GET | `/me`, `/records`, `/records/{id}` | yes | |
| POST | `/records` | yes | `{"text": "...", "engine": "lr"}`, scores and saves |

Signed-in requests send `Authorization: Bearer <token>`. Passwords are stored with `password_hash`, tokens as SHA-256 hashes
that expire after 24 hours, and a reader can only see their own records.

```bash
composer install
composer lint    # php -l on every file
composer stan    # PHPStan level 6
composer test    # PHPUnit: parity with scikit-learn, API, accounts, records, CORS
```

Settings come from environment variables; see [`.env.example`](../.env.example). `bin/migrate.php` creates the tables at start-up.
