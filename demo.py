"""Демонстрация готовых сетей без записи в папку тренировок."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import watch


def main():
    source = Path(__file__).with_name("gen_6821.npz")
    with TemporaryDirectory() as folder:
        watch.DEMO = True
        watch.CHECKPOINT_DIR = Path(folder)
        shutil.copyfile(source, Path(folder) / source.name)
        # Для просмотра одного поколения достаточно статистики из его файла.
        meta = watch.load_gen_data(6821)[-1]
        (Path(folder) / "history.json").write_text(json.dumps([meta]), encoding="utf-8")
        watch.main()


if __name__ == "__main__":
    main()
