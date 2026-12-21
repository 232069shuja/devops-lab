<?php

declare(strict_types=1);

namespace HateSpeech\Tests;

use HateSpeech\LRModel;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

/** The PHP scorer must reproduce scikit-learn's own probabilities (model/golden.json). */
final class LRModelTest extends TestCase
{
    private static LRModel $model;

    public static function setUpBeforeClass(): void
    {
        self::$model = LRModel::load(self::modelDir() . '/lr_model.json');
    }

    public static function modelDir(): string
    {
        return dirname(__DIR__, 2) . '/model';
    }

    /** @return iterable<string, array{string, float}> */
    public static function goldenCases(): iterable
    {
        $cases = json_decode((string) file_get_contents(self::modelDir() . '/golden.json'), true, 512, JSON_THROW_ON_ERROR);
        foreach ($cases as $i => $case) {
            yield "case {$i}" => [$case['text'], (float) $case['p']];
        }
    }

    #[DataProvider('goldenCases')]
    public function testMatchesScikitLearn(string $text, float $expected): void
    {
        self::assertEqualsWithDelta($expected, self::$model->predict($text)['probability'], 1e-4);
    }

    public function testEmptyTextUsesTheIntercept(): void
    {
        $result = self::$model->predict('');
        self::assertGreaterThan(0.0, $result['probability']);
        self::assertLessThan(1.0, $result['probability']);
        self::assertSame([], $result['top_terms']);
    }

    public function testTopTermsAreSortedByMagnitude(): void
    {
        $terms = self::$model->predict('you are a worthless idiot, what a disgusting person')['top_terms'];
        $weights = array_map(static fn (array $t): float => abs($t['weight']), $terms);
        $sorted = $weights;
        rsort($sorted);
        self::assertNotSame([], $weights);
        self::assertSame($sorted, $weights);
    }

    public function testInsultScoresHigherThanPraise(): void
    {
        self::assertGreaterThan(
            self::$model->predict('thank you for the helpful answer')['probability'],
            self::$model->predict('you pathetic idiot')['probability'],
        );
    }
}
