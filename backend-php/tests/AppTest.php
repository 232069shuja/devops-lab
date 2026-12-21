<?php

declare(strict_types=1);

namespace HateSpeech\Tests;

use HateSpeech\App;
use HateSpeech\LRModel;
use HateSpeech\MlClient;
use HateSpeech\MlUnavailable;
use HateSpeech\Store;
use PDO;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

final class AppTest extends TestCase
{
    private Store $store;
    private App $app;

    protected function setUp(): void
    {
        $this->store = new Store(new PDO('sqlite::memory:'));
        $this->store->migrate();
        $this->app = $this->makeApp(null);
    }

    /** @param list<string> $origins */
    private function makeApp(?MlClient $ml, array $origins = ['*']): App
    {
        return new App(
            static fn (): LRModel => LRModel::load(LRModelTest::modelDir() . '/lr_model.json'),
            $ml,
            fn (): Store => $this->store,
            $origins,
        );
    }

    /**
     * @param array<string, string> $headers
     * @return array{status: int, headers: array<string, string>, json: array<string, mixed>}
     */
    private function call(string $method, string $path, mixed $body = null, string $token = '', array $headers = [], ?App $app = null): array
    {
        $headers += ['content-type' => 'application/json'];
        if ($token !== '') {
            $headers['authorization'] = "Bearer {$token}";
        }
        $raw = $body === null ? '' : json_encode($body, JSON_THROW_ON_ERROR);
        $res = ($app ?? $this->app)->handle($method, $path, $raw, $headers);
        return [
            'status' => $res['status'],
            'headers' => $res['headers'],
            'json' => $res['body'] === '' ? [] : json_decode($res['body'], true, 512, JSON_THROW_ON_ERROR),
        ];
    }

    private function signUp(string $name): string
    {
        $res = $this->call('POST', '/register', ['username' => $name, 'password' => 'long enough']);
        self::assertSame(201, $res['status']);
        return $res['json']['token'];
    }

    public function testHealthReportsModelAndMissingMlService(): void
    {
        $res = $this->call('GET', '/health');
        self::assertSame(200, $res['status']);
        self::assertSame('ok', $res['json']['status']);
        self::assertSame('down', $res['json']['ml_service']);
        self::assertTrue($res['json']['engines']['lr']);
        self::assertGreaterThan(0.5, $res['json']['test_metrics']['overall_auc']);
    }

    public function testPredictUsesTheMlServiceWhenItIsUp(): void
    {
        $ml = $this->createMock(MlClient::class);
        $ml->expects(self::once())->method('request')
            ->with('/predict', ['text' => 'hello', 'engine' => 'lr'])
            ->willReturn(['status' => 200, 'json' => ['engine' => 'lr', 'probability' => 0.25, 'flagged' => false, 'threshold' => 0.5, 'top_terms' => []]]);
        $res = $this->call('POST', '/predict', ['text' => 'hello'], app: $this->makeApp($ml));
        self::assertSame(0.25, $res['json']['probability']);
        self::assertSame('ml-service', $res['json']['scored_by']);
    }

    public function testPredictFallsBackToPhpAndSaysSo(): void
    {
        $ml = $this->createStub(MlClient::class);
        $ml->method('request')->willThrowException(new MlUnavailable('down'));
        $app = $this->makeApp($ml);
        $res = $this->call('POST', '/predict', ['text' => 'you are a worthless idiot'], app: $app);
        self::assertSame(200, $res['status']);
        self::assertSame('php-fallback', $res['json']['scored_by']);
        self::assertNotEmpty($res['json']['top_terms']);
        self::assertSame(503, $this->call('POST', '/predict', ['text' => 'hi', 'engine' => 'bert'], app: $app)['status']);
    }

    /** @return iterable<string, array{mixed, int}> */
    public static function badPredictions(): iterable
    {
        yield 'empty object' => [new \stdClass(), 400];
        yield 'list instead of object' => [[1, 2], 400];
        yield 'non-string text' => [['text' => 5], 400];
        yield 'text too long' => [['text' => str_repeat('x', 5001)], 413];
        yield 'unknown engine' => [['text' => 'hello', 'engine' => 'gpt'], 400];
    }

    #[DataProvider('badPredictions')]
    public function testPredictValidation(mixed $payload, int $status): void
    {
        self::assertSame($status, $this->call('POST', '/predict', $payload)['status']);
    }

    public function testPredictRejectsOtherContentTypes(): void
    {
        $res = $this->call('POST', '/predict', ['text' => 'hi'], headers: ['content-type' => 'text/plain']);
        self::assertSame(400, $res['status']);
    }

    public function testProbeIsSortedAndFillsTheTemplate(): void
    {
        $res = $this->call('POST', '/probe', ['template' => 'I am a {group} person.', 'groups' => ['gay', 'Christian', 'woman']]);
        self::assertSame(200, $res['status']);
        self::assertCount(3, $res['json']['results']);
        $scores = array_column($res['json']['results'], 'probability');
        $sorted = $scores;
        rsort($sorted);
        self::assertSame($sorted, $scores);
        foreach ($res['json']['results'] as $row) {
            self::assertStringNotContainsString('{group}', $row['sentence']);
        }
    }

    /** @return iterable<string, array{array<string, mixed>}> */
    public static function badProbes(): iterable
    {
        yield 'missing placeholder' => [['template' => 'no placeholder', 'groups' => ['a']]];
        yield 'empty groups' => [['template' => 'I am {group}', 'groups' => []]];
        yield 'too many groups' => [['template' => 'I am {group}', 'groups' => array_fill(0, 41, 'a')]];
        yield 'non-string group' => [['template' => 'I am {group}', 'groups' => [1]]];
    }

    /** @param array<string, mixed> $payload */
    #[DataProvider('badProbes')]
    public function testProbeValidation(array $payload): void
    {
        self::assertSame(400, $this->call('POST', '/probe', $payload)['status']);
    }

    public function testRegisterLoginLogout(): void
    {
        $this->signUp('reader');
        self::assertSame(409, $this->call('POST', '/register', ['username' => 'reader', 'password' => 'long enough'])['status']);
        self::assertSame(401, $this->call('POST', '/login', ['username' => 'reader', 'password' => 'wrong password'])['status']);
        self::assertSame(401, $this->call('POST', '/login', ['username' => 'nobody', 'password' => 'long enough'])['status']);

        $login = $this->call('POST', '/login', ['username' => 'reader', 'password' => 'long enough']);
        self::assertSame(200, $login['status']);
        $token = $login['json']['token'];
        self::assertSame('reader', $this->call('GET', '/me', token: $token)['json']['username']);
        self::assertSame(200, $this->call('POST', '/logout', token: $token)['status']);
        self::assertSame(401, $this->call('GET', '/me', token: $token)['status']);
    }

    /** @return iterable<string, array{mixed}> */
    public static function badRegistrations(): iterable
    {
        yield 'nothing' => [new \stdClass()];
        yield 'short name' => [['username' => 'ab', 'password' => 'long enough']];
        yield 'odd characters' => [['username' => '<script>', 'password' => 'long enough']];
        yield 'short password' => [['username' => 'reader', 'password' => 'short']];
        yield 'password too long' => [['username' => 'reader', 'password' => str_repeat('x', 73)]];
    }

    #[DataProvider('badRegistrations')]
    public function testRegisterValidation(mixed $payload): void
    {
        self::assertSame(400, $this->call('POST', '/register', $payload)['status']);
    }

    public function testRecordsAreSavedListedAndPrivate(): void
    {
        $alice = $this->signUp('alice');
        $bob = $this->signUp('bob');
        $made = $this->call('POST', '/records', ['text' => 'you are a worthless idiot'], $alice);
        self::assertSame(201, $made['status']);
        self::assertTrue($made['json']['flagged']);
        $second = $this->call('POST', '/records', ['text' => 'thank you, that was kind'], $alice);

        $list = $this->call('GET', '/records', token: $alice)['json']['records'];
        self::assertSame([$second['json']['id'], $made['json']['id']], array_column($list, 'id'));
        $path = '/records/' . $made['json']['id'];
        self::assertSame($made['json'], $this->call('GET', $path, token: $alice)['json']);

        self::assertSame([], $this->call('GET', '/records', token: $bob)['json']['records']);
        self::assertSame(404, $this->call('GET', $path, token: $bob)['status']);
        self::assertSame(400, $this->call('POST', '/records', ['text' => '  '], $alice)['status']);
    }

    public function testRecordsNeedALogin(): void
    {
        self::assertSame(401, $this->call('GET', '/records')['status']);
        self::assertSame(401, $this->call('POST', '/records', ['text' => 'hi'])['status']);
        self::assertSame(401, $this->call('GET', '/records/1')['status']);
        self::assertSame(401, $this->call('GET', '/records', token: str_repeat('a', 64))['status']);
    }

    public function testRoutingAndPreflight(): void
    {
        self::assertSame(204, $this->call('OPTIONS', '/predict')['status']);
        self::assertSame(404, $this->call('GET', '/nope')['status']);
        $wrong = $this->call('GET', '/predict');
        self::assertSame(405, $wrong['status']);
        self::assertSame('POST, OPTIONS', $wrong['headers']['Allow']);
    }

    public function testCorsAllowsOnlyConfiguredOrigins(): void
    {
        $app = $this->makeApp(null, ['http://ui.test']);
        $ok = $this->call('OPTIONS', '/records', headers: ['origin' => 'http://ui.test'], app: $app);
        self::assertSame('http://ui.test', $ok['headers']['Access-Control-Allow-Origin']);
        self::assertStringContainsString('Authorization', $ok['headers']['Access-Control-Allow-Headers']);
        $no = $this->call('OPTIONS', '/records', headers: ['origin' => 'http://evil.test'], app: $app);
        self::assertArrayNotHasKey('Access-Control-Allow-Origin', $no['headers']);
    }

    public function testUnexpectedErrorsDoNotLeakDetails(): void
    {
        $log = ini_set('error_log', '/dev/null');
        $app = new App(
            static fn (): LRModel => throw new \RuntimeException('secret path'),
            null,
            fn (): Store => $this->store,
        );
        $res = $this->call('GET', '/health', app: $app);
        ini_set('error_log', (string) $log);
        self::assertSame(500, $res['status']);
        self::assertStringNotContainsString('secret', (string) json_encode($res['json']));
    }
}
