#!/bin/bash
cd /mnt/hp-ex900/volta/volta-revival-main
echo "=== literal *** in src/apps ==="
grep -rnF "***" src apps --include=*.cpp --include=*.h 2>/dev/null | grep -viE "test|/tests/| \* |^\s*\*" | head -25
echo "=== argv writes ==="
grep -rnE "argv\[[a-z0-9]+\] *=|memcpy\(argv|strcpy\(argv|memset\(argv" src apps --include=*.cpp --include=*.h 2>/dev/null | head -15
echo "=== api-key flag handling ==="
grep -rnF "api-key" src apps --include=*.cpp --include=*.h 2>/dev/null | grep -v test | head -15
