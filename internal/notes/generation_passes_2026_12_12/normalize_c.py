"""Print C with generated value numbers (v123) blanked, so a diff shows only changes in structure."""

import re
import sys

print(re.sub(r"\bv\d+\b", "v#", open(sys.argv[1]).read()), end="")
