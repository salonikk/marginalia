import os

TEST_DATABASE_URL = os.environ.get(
    "MARGINALIA_TEST_DATABASE_URL",
    "postgresql://marginalia:marginalia@localhost:5433/marginalia_test",
)
