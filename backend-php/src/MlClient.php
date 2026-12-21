<?php

declare(strict_types=1);

namespace HateSpeech;

/** Calls the Python research model service over the internal Docker network. */
class MlClient
{
    public function __construct(private readonly string $baseUrl, private readonly int $timeoutSeconds = 10)
    {
    }

    /**
     * @param array<string, mixed>|null $payload null sends a GET
     * @return array{status: int, json: array<string, mixed>}
     * @throws MlUnavailable
     */
    public function request(string $path, ?array $payload = null): array
    {
        $url = rtrim($this->baseUrl, '/') . $path;
        if ($url === '') {
            throw new MlUnavailable('No ML service URL configured');
        }
        $curl = curl_init($url);
        if ($curl === false) {
            throw new MlUnavailable('Could not initialise the HTTP client');
        }
        curl_setopt_array($curl, [
            CURLOPT_RETURNTRANSFER => true,
            CURLOPT_CONNECTTIMEOUT => 2,
            CURLOPT_TIMEOUT => $this->timeoutSeconds,
        ]);
        if ($payload !== null) {
            curl_setopt_array($curl, [
                CURLOPT_POST => true,
                CURLOPT_HTTPHEADER => ['Content-Type: application/json'],
                CURLOPT_POSTFIELDS => json_encode($payload, JSON_THROW_ON_ERROR),
            ]);
        }
        $body = curl_exec($curl);
        $status = (int) curl_getinfo($curl, CURLINFO_RESPONSE_CODE);
        $error = curl_error($curl);
        if (!is_string($body)) {
            throw new MlUnavailable($error);
        }
        $json = json_decode($body, true);
        if (!is_array($json)) {
            throw new MlUnavailable("ML service answered {$status} without JSON");
        }
        return ['status' => $status, 'json' => $json];
    }
}
