
from pathlib import Path
import numpy as np

from src.pipeline import Pipeline

class BatchProcessor:
    def __init__(
        sub_id_list: list[str],
        output_dir: str | Path
    ):
        self.sub_id_list = sub_id_list
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # placeholders
        self.X_all = []
        self.y_all = []
        self.subjects = []
    
    def _loop_participants(
        self
    ):
        # initialise pipeline
        path = Path.cwd()
        print(f"Current working dir: {path}")
        env = 'local'
        if env=='local':
            root = path.parents[1]
            print(f"root {root}")

        for id in self.sub_id_list:
            sub_id = id

            print(f"Processing subject {sub_id}")

            base = Path(f"/work/MEG_data/workshop_data/{sub_id}")
            raw_path = next(base.glob("*/workshop_2025_raw.fif"), None)
            if raw_path is None:
                raise FileNotFoundError(...)
            print(f"raw_path {raw_path}")

            event_id_map = dict(
                res0 = 210,
                res1 = 212,
                res2 = 214,
                res3 = 216,
            )
            trans_path = next(base.glob("*/workshop_2025-trans.fif"), None)
            if trans_path is None:
                raise FileNotFoundError(...)
            print(f"trans_path {trans_path}")

            freesurfer = f"{root}/freesurfer"
            src_path = f"{freesurfer}/{sub_id}/bem/{sub_id}-oct-6-src.fif"
            bem_path = f"{freesurfer}/{sub_id}/bem/{sub_id}-5120-bem-sol.fif"
            label_path = [

            ]
            roi_analysis = False

            pipe = Pipeline(
                raw_path=raw_path,
                event_id_map=event_id_map,
                trans_path=trans_path,
                src_path=src_path,
                bem_path=bem_path,
                subjects_dir=freesurfer,
                subjects_dir_key=sub_id,
                subject_id=sub_id,
                label_path=label_path,
            )
            pipe.run()

            X = pipe.X
            y = pipe.y

            # Store in memory (optional)
            self.X_all.append(X)
            self.y_all.append(y)
            self.subjects.append(sub_id)

            # Save to disk for later use
            out_path = self.output_dir / f"{sub_id}_features.npz"
            np.savez_compressed(out_path, X=X, y=y, subject=sub_id)
            print(f"Saved: {out_path}")