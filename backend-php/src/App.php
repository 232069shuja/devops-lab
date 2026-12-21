<?php

declare(strict_types=1);

namespace HateSpeech;

use Closure;
use stdClass;
use Throwable;

/**
 * The platform's public API. PHP owns accounts, sessions, saved records, validation and CORS, and
 * sends inference to the Python model service. If that service is down, logistic regression falls
 * back to the PHP scorer; every result says which one ran in `scored_by`.
 *
 *   GET  /health              liveness, engines and model metadata
 *   POST /predict             {"text", "engine"?: "lr" | "bert"}
 *   POST /probe               {"template", "groups", "engine"?}
 *   POST /register, /login    {"username", "password"} -> bearer token
 *   POST /logout, GET /me     (token)
 *   GET  /records             (token) the user's saved readings
 *   POST /records             (token) {"text", "engine"?} score and save
 *   GET  /records/{id}        (token) one saved reading
 *
 * Research prototype, not a moderation tool.
 *
 * @phpstan-type Response array{status: int, headers: array<string, string>, body: string}
 */
final class App
{
    public const MAX_TEXT = 5000;
    public const MAX_TEMPLATE = 500;
    public const MAX_GROUPS = 40;
    public const MAX_GROUP_LEN = 60;
    public const ENGINES = ['lr', 'bert'];
    private const BERT_DOWN = 'BERT engine unavailable: the ML service is not reachable';

    /** @var array<string, string> */
    private array $headers = [];
    private ?Store $openStore = null;

    /**
     * @param Closure(): LRModel $model loaded only when needed
     * @param Closure(): Store $store connected only when needed
     * @param list<string> $origins allowed CORS origins; "*" allows any
     */
    public function __construct(
        private readonly Closure $model,
        private readonly ?MlClient $ml,
        private readonly Closure $store,
        private readonly array $origins = ['*'],
    ) {
    }

    /**
     * @param array<string, string> $headers lower-case names
     * @return Response
     */
    public function handle(string $method, string $path, string $rawBody = '', array $headers = []): array
    {
        $this->headers = $headers;
        $method = strtoupper($method);
        if ($method === 'OPTIONS') {
            return ['status' => 204, 'headers' => $this->corsHeaders(), 'body' => ''];
        }

        $recordId = preg_match('#^/records/(\d{1,9})$#', $path, $m) === 1 ? (int) $m[1] : null;
        $routes = $recordId !== null ? ['GET' => fn () => $this->showRecord($recordId)] : match ($path) {
            '/health' => ['GET' => fn () => $this->health()],
            '/predict' => ['POST' => fn () => $this->predict($rawBody)],
            '/probe' => ['POST' => fn () => $this->probe($rawBody)],
            '/register' => ['POST' => fn () => $this->register($rawBody)],
            '/login' => ['POST' => fn () => $this->login($rawBody)],
            '/logout' => ['POST' => fn () => $this->logout()],
            '/me' => ['GET' => fn () => $this->me()],
            '/records' => [
                'GET' => fn () => $this->listRecords(),
                'POST' => fn () => $this->createRecord($rawBody),
            ],
            default => null,
        };
        if ($routes === null) {
            return $this->json(['error' => 'Not found.'], 404);
        }
        if (!isset($routes[$method])) {
            $allow = implode(', ', [...array_keys($routes), 'OPTIONS']);
            return $this->json(['error' => 'Method not allowed.'], 405, ['Allow' => $allow]);
        }
        try {
            return $routes[$method]();
        } catch (Throwable $e) {
            error_log((string) $e);
            return $this->json(['error' => 'Internal server error.'], 500);
        }
    }

    // ---------------------------------------------------------------- research endpoints

    /** @return Response */
    private function health(): array
    {
        $ml = null;
        try {
            $ml = $this->ml?->request('/health')['json'];
        } catch (MlUnavailable) {
            // reported below
        }
        $model = ($this->model)();
        $spec = $model->getSpec();
        return $this->json([
            'status' => 'ok',
            'backend' => 'php',
            'ml_service' => $ml === null ? 'down' : 'up',
            'engines' => ['lr' => true, 'bert' => (bool) ($ml['engines']['bert'] ?? false)],
            'bert_status' => $ml['bert_status'] ?? 'the ML service is not reachable',
            'model' => $spec['trained_on'] ?? null,
            'label' => $spec['label'] ?? null,
            'threshold' => $model->getThreshold(),
            'test_metrics' => $spec['test_metrics'] ?? null,
        ]);
    }

    /** @return Response */
    private function predict(string $rawBody): array
    {
        $input = $this->readText($rawBody);
        if (isset($input['status'])) {
            return $input;
        }
        $result = $this->score($input['text'], $input['engine']);
        return $result === null ? $this->error(self::BERT_DOWN, 503) : $this->json($result);
    }

    /** @return Response */
    private function probe(string $rawBody): array
    {
        $body = $this->decode($rawBody);
        if ($body === null) {
            return $this->error("Send a JSON object with 'template' and 'groups'.");
        }
        $template = $body->template ?? null;
        $groups = $body->groups ?? null;
        $engine = $body->engine ?? 'lr';
        if (!is_string($template) || !str_contains($template, '{group}')) {
            return $this->error("'template' must be a string containing {group}.");
        }
        if (mb_strlen($template) > self::MAX_TEMPLATE) {
            return $this->error("'template' is limited to " . self::MAX_TEMPLATE . ' characters.', 413);
        }
        if (!self::validGroups($groups)) {
            return $this->error("'groups' must be a list of 1-" . self::MAX_GROUPS . ' short strings.');
        }
        if (!in_array($engine, self::ENGINES, true)) {
            return $this->error("'engine' must be one of " . json_encode(self::ENGINES) . '.');
        }

        $reply = $this->askMl('/probe', ['template' => $template, 'groups' => $groups, 'engine' => $engine], 'results');
        if ($reply !== null) {
            return $this->json($reply);
        }
        if ($engine === 'bert') {
            return $this->error(self::BERT_DOWN, 503);
        }
        $model = ($this->model)();
        $rows = [];
        foreach ($groups as $group) {
            $sentence = str_replace('{group}', $group, $template);
            $rows[] = [
                'group' => $group,
                'sentence' => $sentence,
                'probability' => $model->predict($sentence)['probability'],
            ];
        }
        usort($rows, static fn (array $a, array $b): int => $b['probability'] <=> $a['probability']);
        return $this->json([
            'engine' => 'lr',
            'threshold' => $model->getThreshold(),
            'results' => $rows,
            'scored_by' => 'php-fallback',
        ]);
    }

    /** @return array<string, mixed>|null null when BERT was asked for and is not available */
    private function score(string $text, string $engine): ?array
    {
        $reply = $this->askMl('/predict', ['text' => $text, 'engine' => $engine], 'probability');
        if ($reply !== null) {
            return $reply;
        }
        if ($engine === 'bert') {
            return null;
        }
        return ['engine' => 'lr'] + ($this->model)()->predict($text) + ['scored_by' => 'php-fallback'];
    }

    /**
     * @param array<string, mixed> $payload
     * @return array<string, mixed>|null null when the service is down or cannot serve this engine
     */
    private function askMl(string $path, array $payload, string $requiredKey): ?array
    {
        try {
            $reply = $this->ml?->request($path, $payload);
        } catch (MlUnavailable $e) {
            error_log('ML service unavailable: ' . $e->getMessage());
            return null;
        }
        if ($reply === null || $reply['status'] !== 200 || !isset($reply['json'][$requiredKey])) {
            return null;
        }
        return $reply['json'] + ['scored_by' => 'ml-service'];
    }

    // ---------------------------------------------------------------- accounts and records

    /** @return Response */
    private function register(string $rawBody): array
    {
        $body = $this->decode($rawBody);
        $username = $body->username ?? null;
        $password = $body->password ?? null;
        if (!is_string($username) || preg_match('/^[A-Za-z0-9_.-]{3,40}$/D', $username) !== 1) {
            return $this->error("'username' must be 3-40 letters, digits, dots, dashes or underscores.");
        }
        // bcrypt ignores everything after 72 bytes
        if (!is_string($password) || strlen($password) < 8 || strlen($password) > 72) {
            return $this->error("'password' must be 8-72 characters.");
        }
        $id = $this->store()->createUser($username, $password);
        if ($id === null) {
            return $this->error('That username is taken.', 409);
        }
        return $this->json(['username' => $username, 'token' => $this->store()->openSession($id)], 201);
    }

    /** @return Response */
    private function login(string $rawBody): array
    {
        $body = $this->decode($rawBody);
        $username = $body->username ?? null;
        $password = $body->password ?? null;
        if (!is_string($username) || !is_string($password)) {
            return $this->error("Send 'username' and 'password'.");
        }
        $id = $this->store()->verifyUser($username, $password);
        if ($id === null) {
            return $this->error('Wrong username or password.', 401);
        }
        return $this->json(['username' => $username, 'token' => $this->store()->openSession($id)]);
    }

    /** @return Response */
    private function logout(): array
    {
        $this->store()->closeSession($this->token());
        return $this->json(['status' => 'signed out']);
    }

    /** @return Response */
    private function me(): array
    {
        $user = $this->user();
        return $user === null ? $this->unauthorised() : $this->json(['username' => $user['username']]);
    }

    /** @return Response */
    private function listRecords(): array
    {
        $user = $this->user();
        return $user === null
            ? $this->unauthorised()
            : $this->json(['records' => $this->store()->records($user['id'])]);
    }

    /** @return Response */
    private function showRecord(int $id): array
    {
        $user = $this->user();
        if ($user === null) {
            return $this->unauthorised();
        }
        $record = $this->store()->record($user['id'], $id);
        return $record === null ? $this->error('No such record.', 404) : $this->json($record);
    }

    /** @return Response */
    private function createRecord(string $rawBody): array
    {
        $user = $this->user();
        if ($user === null) {
            return $this->unauthorised();
        }
        $input = $this->readText($rawBody);
        if (isset($input['status'])) {
            return $input;
        }
        if (trim($input['text']) === '') {
            return $this->error("'text' must not be empty.");
        }
        $result = $this->score($input['text'], $input['engine']);
        if ($result === null) {
            return $this->error(self::BERT_DOWN, 503);
        }
        return $this->json($this->store()->addRecord($user['id'], $input['text'], $result), 201);
    }

    // ---------------------------------------------------------------- helpers

    private function store(): Store
    {
        return $this->openStore ??= ($this->store)();
    }

    private function token(): string
    {
        return preg_match('/^Bearer ([a-f0-9]{64})$/D', $this->headers['authorization'] ?? '', $m) === 1 ? $m[1] : '';
    }

    /** @return array{id: int, username: string}|null */
    private function user(): ?array
    {
        $token = $this->token();
        return $token === '' ? null : $this->store()->userForToken($token);
    }

    /** @return array{text: string, engine: string}|Response the input, or an error response */
    private function readText(string $rawBody): array
    {
        $body = $this->decode($rawBody);
        if ($body === null) {
            return $this->error('Send a JSON object like {"text": "..."}.');
        }
        $text = $body->text ?? null;
        $engine = $body->engine ?? 'lr';
        if (!is_string($text)) {
            return $this->error("'text' must be a string.");
        }
        if (mb_strlen($text) > self::MAX_TEXT) {
            return $this->error("'text' is limited to " . self::MAX_TEXT . ' characters.', 413);
        }
        if (!is_string($engine) || !in_array($engine, self::ENGINES, true)) {
            return $this->error("'engine' must be one of " . json_encode(self::ENGINES) . '.');
        }
        return ['text' => $text, 'engine' => $engine];
    }

    /** @phpstan-assert-if-true non-empty-list<string> $groups */
    private static function validGroups(mixed $groups): bool
    {
        if (!is_array($groups) || !array_is_list($groups) || $groups === [] || count($groups) > self::MAX_GROUPS) {
            return false;
        }
        foreach ($groups as $group) {
            if (!is_string($group) || $group === '' || mb_strlen($group) > self::MAX_GROUP_LEN) {
                return false;
            }
        }
        return true;
    }

    private function decode(string $rawBody): ?stdClass
    {
        if (stripos($this->headers['content-type'] ?? '', 'application/json') === false) {
            return null;
        }
        $decoded = json_decode($rawBody, false, 32);
        return $decoded instanceof stdClass ? $decoded : null;
    }

    /** @return Response */
    private function unauthorised(): array
    {
        return $this->json(['error' => 'Please sign in.'], 401, ['WWW-Authenticate' => 'Bearer']);
    }

    /** @return Response */
    private function error(string $message, int $status = 400): array
    {
        return $this->json(['error' => $message], $status);
    }

    /**
     * @param array<string, mixed> $payload
     * @param array<string, string> $extra
     * @return Response
     */
    private function json(array $payload, int $status = 200, array $extra = []): array
    {
        return [
            'status' => $status,
            'headers' => ['Content-Type' => 'application/json; charset=utf-8', 'Cache-Control' => 'no-store']
                + $this->corsHeaders() + $extra,
            'body' => json_encode($payload, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE | JSON_THROW_ON_ERROR),
        ];
    }

    /** @return array<string, string> */
    private function corsHeaders(): array
    {
        $origin = $this->headers['origin'] ?? '';
        $any = in_array('*', $this->origins, true);
        if (!$any && !in_array($origin, $this->origins, true)) {
            return ['Vary' => 'Origin'];
        }
        return [
            'Access-Control-Allow-Origin' => $any ? '*' : $origin,
            'Access-Control-Allow-Methods' => 'GET, POST, OPTIONS',
            'Access-Control-Allow-Headers' => 'Content-Type, Authorization',
            'Vary' => 'Origin',
        ];
    }
}
