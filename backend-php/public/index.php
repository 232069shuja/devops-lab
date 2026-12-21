<?php

declare(strict_types=1);

require __DIR__ . '/../vendor/autoload.php';

use HateSpeech\App;
use HateSpeech\LRModel;
use HateSpeech\MlClient;
use HateSpeech\Store;

$modelPath = getenv('LR_MODEL') ?: dirname(__DIR__, 2) . '/model/lr_model.json';
$mlUrl = getenv('ML_SERVICE_URL') ?: '';
$origins = array_values(array_filter(array_map('trim', explode(',', getenv('CORS_ORIGINS') ?: ''))));

$app = new App(
    static fn (): LRModel => LRModel::load($modelPath),
    $mlUrl === '' ? null : new MlClient($mlUrl),
    static fn (): Store => Store::fromEnvironment(),
    $origins,
);

$path = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH);
$headers = array_change_key_case(getallheaders(), CASE_LOWER);
$response = $app->handle(
    $_SERVER['REQUEST_METHOD'] ?? 'GET',
    is_string($path) ? $path : '/',
    (string) file_get_contents('php://input'),
    $headers,
);

http_response_code($response['status']);
foreach ($response['headers'] as $name => $value) {
    header($name . ': ' . $value);
}
echo $response['body'];
