<?php

declare(strict_types=1);

namespace HateSpeech;

use RuntimeException;

/** The ML service could not be reached, or answered with something unusable. */
final class MlUnavailable extends RuntimeException
{
}
