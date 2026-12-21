<?php

declare(strict_types=1);

namespace HateSpeech;

use InvalidArgumentException;
use JsonException;
use RuntimeException;

/**
 * Pure-PHP scorer for the exported TF-IDF + logistic regression model.
 *
 * Mirrors scikit-learn's TfidfVectorizer(lowercase, stop_words='english',
 * ngram_range=(1, 2), sublinear_tf=True, norm='l2') followed by LogisticRegression.
 * Verified against model/golden.json in tests/LRModelTest.php.
 */
final class LRModel
{
    /** @var array<string, mixed> */
    private array $spec;
    private float $threshold;
    private float $intercept;
    /** @var array<string, true> */
    private array $stopWords;
    /** @var string[] */
    private array $terms;
    /** @var array<string|int, int> */
    private array $index;
    /** @var float[] */
    private array $idf;
    /** @var float[] */
    private array $coef;

    /**
     * @param array<string, mixed> $spec
     */
    public function __construct(array $spec)
    {
        $required = ['threshold', 'intercept', 'stop_words', 'terms', 'idf', 'coef'];
        foreach ($required as $key) {
            if (!array_key_exists($key, $spec)) {
                throw new InvalidArgumentException("Missing required model key: {$key}");
            }
        }

        $this->spec = $spec;
        $this->threshold = (float) $spec['threshold'];
        $this->intercept = (float) $spec['intercept'];

        $this->stopWords = [];
        foreach ($spec['stop_words'] as $word) {
            $this->stopWords[(string) $word] = true;
        }

        $this->terms = [];
        $this->index = [];
        foreach ($spec['terms'] as $i => $term) {
            $str = (string) $term;
            $this->terms[(int) $i] = $str;
            $this->index[$str] = (int) $i;
        }

        $this->idf = array_map('floatval', $spec['idf']);
        $this->coef = array_map('floatval', $spec['coef']);
    }

    /**
     * @throws RuntimeException|JsonException|InvalidArgumentException
     */
    public static function load(string $path): self
    {
        if (!is_file($path)) {
            throw new RuntimeException("Model file not found: {$path}");
        }
        $raw = file_get_contents($path);
        if ($raw === false) {
            throw new RuntimeException("Failed to read model file: {$path}");
        }
        /** @var mixed $data */
        $data = json_decode($raw, true, 512, JSON_THROW_ON_ERROR);
        if (!is_array($data)) {
            throw new InvalidArgumentException("Model file must decode to a JSON object: {$path}");
        }
        return new self($data);
    }

    /**
     * @return array<string, mixed>
     */
    public function getSpec(): array
    {
        return $this->spec;
    }

    public function getThreshold(): float
    {
        return $this->threshold;
    }

    /**
     * Extract unigrams and consecutive bigrams over stop-word-filtered tokens,
     * matching scikit-learn's token_pattern=(?u)\b\w\w+\b.
     *
     * @return string[]
     */
    private function terms(string $text): array
    {
        $lower = function_exists('mb_strtolower')
            ? mb_strtolower($text, 'UTF-8')
            : strtolower($text);

        $matches = [];
        $matched = preg_match_all('/[\p{L}\p{N}_]{2,}/u', $lower, $matches);
        if ($matched === false || $matched === 0) {
            return [];
        }

        $tokens = [];
        foreach ($matches[0] as $tok) {
            if (!isset($this->stopWords[$tok])) {
                $tokens[] = $tok;
            }
        }

        $terms = $tokens;
        $count = count($tokens);
        for ($i = 0; $i + 1 < $count; $i++) {
            $terms[] = $tokens[$i] . ' ' . $tokens[$i + 1];
        }

        return $terms;
    }

    /**
     * Per-feature contribution to the logit, keyed by feature index:
     * coef * (L2-normalized sublinear tf-idf).
     *
     * @return array<int, float>
     */
    public function contributions(string $text): array
    {
        $counts = [];
        foreach ($this->terms($text) as $term) {
            $i = $this->index[$term] ?? null;
            if ($i !== null) {
                $counts[$i] = ($counts[$i] ?? 0) + 1;
            }
        }

        if ($counts === []) {
            return [];
        }

        $x = [];
        $sumSq = 0.0;
        foreach ($counts as $i => $count) {
            $value = (1.0 + log((float) $count)) * $this->idf[$i];
            $x[$i] = $value;
            $sumSq += $value * $value;
        }

        $norm = sqrt($sumSq);
        if ($norm === 0.0) {
            return [];
        }

        $contrib = [];
        foreach ($x as $i => $value) {
            $contrib[$i] = $this->coef[$i] * $value / $norm;
        }
        return $contrib;
    }

    /**
     * @return array{
     *     probability: float,
     *     flagged: bool,
     *     threshold: float,
     *     top_terms: list<array{term: string, weight: float}>
     * }
     */
    public function predict(string $text): array
    {
        $contrib = $this->contributions($text);
        $logit = $this->intercept + array_sum($contrib);
        $p = $logit > -700.0 ? 1.0 / (1.0 + exp(-$logit)) : 0.0;

        // Sort contributions by descending absolute weight while preserving feature indices.
        $indices = array_keys($contrib);
        usort($indices, static function (int $a, int $b) use ($contrib): int {
            return abs($contrib[$b]) <=> abs($contrib[$a]);
        });

        $topTerms = [];
        foreach (array_slice($indices, 0, 8) as $i) {
            $topTerms[] = [
                'term' => $this->terms[$i],
                'weight' => round($contrib[$i], 4),
            ];
        }

        return [
            'probability' => $p,
            'flagged' => $p >= $this->threshold,
            'threshold' => $this->threshold,
            'top_terms' => $topTerms,
        ];
    }

    /**
     * @param string[] $texts
     * @return float[]
     */
    public function predictMany(array $texts): array
    {
        $scores = [];
        foreach ($texts as $text) {
            $scores[] = $this->predict($text)['probability'];
        }
        return $scores;
    }
}
