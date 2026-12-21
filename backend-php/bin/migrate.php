<?php

declare(strict_types=1);

require __DIR__ . '/../vendor/autoload.php';

use HateSpeech\Store;

// Creates missing tables. Retries, because the database can take a few seconds to accept connections.
for ($attempt = 1; ; $attempt++) {
    try {
        Store::fromEnvironment()->migrate();
        echo "Database ready\n";
        exit(0);
    } catch (PDOException $e) {
        if ($attempt >= 15) {
            fwrite(STDERR, 'Database unavailable: ' . $e->getMessage() . "\n");
            exit(1);
        }
        sleep(2);
    }
}
