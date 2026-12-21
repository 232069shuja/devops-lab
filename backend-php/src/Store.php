<?php

declare(strict_types=1);

namespace HateSpeech;

use PDO;
use PDOException;

/** Users, login sessions and saved readings. Runs on MariaDB/MySQL; tests use in-memory SQLite. */
final class Store
{
    public const SESSION_SECONDS = 86400;

    public function __construct(private readonly PDO $pdo)
    {
        $pdo->setAttribute(PDO::ATTR_ERRMODE, PDO::ERRMODE_EXCEPTION);
        $pdo->setAttribute(PDO::ATTR_DEFAULT_FETCH_MODE, PDO::FETCH_ASSOC);
    }

    public static function fromEnvironment(): self
    {
        $dsn = sprintf(
            'mysql:host=%s;port=%s;dbname=%s;charset=utf8mb4',
            getenv('DB_HOST') ?: 'db',
            getenv('DB_PORT') ?: '3306',
            getenv('DB_NAME') ?: 'margin_notes',
        );
        return new self(new PDO($dsn, getenv('DB_USER') ?: '', getenv('DB_PASSWORD') ?: '', [
            PDO::ATTR_TIMEOUT => 3,
            PDO::ATTR_EMULATE_PREPARES => false,
        ]));
    }

    public function migrate(): void
    {
        $id = $this->pdo->getAttribute(PDO::ATTR_DRIVER_NAME) === 'sqlite'
            ? 'INTEGER PRIMARY KEY AUTOINCREMENT'
            : 'INTEGER PRIMARY KEY AUTO_INCREMENT';
        $this->pdo->exec("CREATE TABLE IF NOT EXISTS users (
            id {$id},
            username VARCHAR(40) NOT NULL UNIQUE,
            password_hash VARCHAR(255) NOT NULL,
            created_at INTEGER NOT NULL
        )");
        $this->pdo->exec('CREATE TABLE IF NOT EXISTS sessions (
            token_hash CHAR(64) PRIMARY KEY,
            user_id INTEGER NOT NULL,
            expires_at INTEGER NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )');
        $this->pdo->exec("CREATE TABLE IF NOT EXISTS records (
            id {$id},
            user_id INTEGER NOT NULL,
            text TEXT NOT NULL,
            engine VARCHAR(10) NOT NULL,
            probability DOUBLE PRECISION NOT NULL,
            flagged INTEGER NOT NULL,
            scored_by VARCHAR(20) NOT NULL,
            top_terms TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )");
    }

    /** @return int|null the new user id, or null when the username is taken */
    public function createUser(string $username, string $password): ?int
    {
        try {
            $this->run(
                'INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)',
                [$username, password_hash($password, PASSWORD_DEFAULT), time()],
            );
        } catch (PDOException $e) {
            if ((string) $e->getCode() === '23000') {
                return null;
            }
            throw $e;
        }
        return (int) $this->pdo->lastInsertId();
    }

    public function verifyUser(string $username, string $password): ?int
    {
        $row = $this->run('SELECT id, password_hash FROM users WHERE username = ?', [$username])->fetch();
        // Always hash something, so response time does not reveal which usernames exist.
        static $dummy = null;
        $dummy ??= password_hash('unused', PASSWORD_DEFAULT);
        $ok = password_verify($password, $row === false ? $dummy : $row['password_hash']);
        return $row !== false && $ok ? (int) $row['id'] : null;
    }

    /** Returns the bearer token. Only its hash is stored. */
    public function openSession(int $userId): string
    {
        $this->run('DELETE FROM sessions WHERE expires_at < ?', [time()]);
        $token = bin2hex(random_bytes(32));
        $this->run(
            'INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)',
            [hash('sha256', $token), $userId, time() + self::SESSION_SECONDS],
        );
        return $token;
    }

    public function closeSession(string $token): void
    {
        $this->run('DELETE FROM sessions WHERE token_hash = ?', [hash('sha256', $token)]);
    }

    /** @return array{id: int, username: string}|null */
    public function userForToken(string $token): ?array
    {
        $row = $this->run(
            'SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id
             WHERE s.token_hash = ? AND s.expires_at >= ?',
            [hash('sha256', $token), time()],
        )->fetch();
        return $row === false ? null : ['id' => (int) $row['id'], 'username' => (string) $row['username']];
    }

    /**
     * @param array<string, mixed> $result
     * @return array<string, mixed>
     */
    public function addRecord(int $userId, string $text, array $result): array
    {
        $this->run(
            'INSERT INTO records (user_id, text, engine, probability, flagged, scored_by, top_terms, created_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            [
                $userId, $text, $result['engine'], $result['probability'], $result['flagged'] ? 1 : 0,
                $result['scored_by'], json_encode($result['top_terms'], JSON_THROW_ON_ERROR), time(),
            ],
        );
        $record = $this->record($userId, (int) $this->pdo->lastInsertId());
        assert($record !== null);
        return $record;
    }

    /** @return array<string, mixed>|null */
    public function record(int $userId, int $id): ?array
    {
        $row = $this->run('SELECT * FROM records WHERE id = ? AND user_id = ?', [$id, $userId])->fetch();
        return $row === false ? null : self::present($row);
    }

    /** @return list<array<string, mixed>> newest first */
    public function records(int $userId, int $limit = 100): array
    {
        $rows = $this->run(
            'SELECT * FROM records WHERE user_id = ? ORDER BY id DESC LIMIT ' . max(1, min(100, $limit)),
            [$userId],
        )->fetchAll();
        return array_values(array_map(self::present(...), $rows));
    }

    /**
     * @param array<string, mixed> $row
     * @return array<string, mixed>
     */
    private static function present(array $row): array
    {
        return [
            'id' => (int) $row['id'],
            'text' => $row['text'],
            'engine' => $row['engine'],
            'probability' => (float) $row['probability'],
            'flagged' => (bool) $row['flagged'],
            'scored_by' => $row['scored_by'],
            'top_terms' => json_decode((string) $row['top_terms'], true),
            'created_at' => gmdate('c', (int) $row['created_at']),
        ];
    }

    /** @param list<mixed> $params */
    private function run(string $sql, array $params): \PDOStatement
    {
        $statement = $this->pdo->prepare($sql);
        $statement->execute($params);
        return $statement;
    }
}
