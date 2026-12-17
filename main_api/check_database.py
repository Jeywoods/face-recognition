
from database import init_database, get_connection

init_database()

with get_connection() as connection:
    result = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()

    print("Таблицы базы данных:")

    for row in result:
        print("-", row["name"])

print("SQLite успешно инициализирована!")
