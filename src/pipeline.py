"""

"""
import numpy as np
from pathlib import Path
import mne ## MNE-Python for analysing data
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
# custom imports
from src.utils import vprint
from src.plotting import plot_accuracy

class Pipeline:
    def __init__(
        self,
        raw_path: str,
        event_id_map: dict,
        trans_path: str,
        src_path: str,
        bem_path: str,
        subjects_dir: str,
        subjects_dir_key: str,
        subject_id: str,
        label_path: list[str] | None,
        output_dir: Path,
        plot_export: bool = True,
        classification_mode: str = "combined"
    ):
        self.raw_path = raw_path
        self.event_id_map = event_id_map
        self.trans_path = trans_path
        self.src_path = src_path
        self.bem_path = bem_path
        self.subjects_dir = subjects_dir
        self.subjects_dir_key = subjects_dir_key # often sub id
        self.subject_id = subject_id
        self.label_path = label_path
        self.output_dir = output_dir
        self.plot_export = plot_export
        self.classification_mode = classification_mode

        # Placeholders
        self.cleaned_raw = None
        self.epochs = None
        self.evokeds = None
        self.stcs = None
        self.label_stcs = {}
        self.label_names = []
        self.X = None
        self.y = None
        self.label_Xs = {}
        self.label_ys = {}
        self.results = {}
        self.n_samples = 0

    def run(self,
            with_checkpoints: bool = False):
        """Run the full pipeline"""
        if with_checkpoints:
            # load available data from output_dir
            self.load()
            if self.cleaned_raw is None or self.epochs is None or self.evokeds is None or self.stcs is None:
                self.preprocess()
                self.save(
                    items=["raw", "epochs", "evokeds", "stcs"]
                )
            else:
                print("skipped preprocess step")
            
            vprint(f"self.label_path {self.label_path}")
            if self.label_path:
                if self.label_stcs is None or self.label_names is None or self.label_Xs is None or self.label_ys is None or self.n_samples==0:
                    self.analyse()
                    self.save(
                        items=["label_stcs", "label_features"]
                    )
                else:
                    print("skipped analysis step")
            else:
                if self.X is None or self.y is None or self.n_samples==0:
                    self.analyse()
                    self.save(
                        items=["stcs", "features"]
                    )
                else:
                    print("skipped analysis step")

            if not self.results:
                self.classification(mode=self.classification_mode)
                self.save(
                        items=["results"]
                    )
            else:
                print("skipped classification step")
            
        else:
            self.preprocess()
            self.save(
                    items=["raw", "epochs", "evokeds", "stcs"]
                )
            self.analyse()
            self.save(
                        items=["label_stcs", "label_features"]
                    )
            self.classification(mode=self.classification_mode)
            self.save(
                    items=["results"]
                )
        return self.results

    def preprocess(self):
        """Clean raw, epoch, and source reconstruct"""
        # clear class memory
        self.cleaned_raw = None
        self.epochs = None
        self.evokeds = None
        self.stcs = None
        
        # init preprocess step
        self.cleaned_raw = clean(self.raw_path)
        self.epochs, self.evokeds = events_epoch_evoke(
            self.cleaned_raw,
            self.event_id_map
        )
        self.stcs = source_reconstruction(
            self.evokeds,
            self.epochs,
            self.cleaned_raw,
            self.trans_path,
            self.src_path,
            self.bem_path
        )

    def analyse(self):
        """Perform ROI extraction and classification"""
        print(f"analys() function starts")
        vprint(f"label_path {self.label_path}")
        
        if self.label_path:
            for i, label_str in enumerate(self.label_path):
                # extract ROI stc and get label name
                label_stc, label_name = extract_roi(
                    self.stcs,
                    self.subjects_dir,
                    self.subjects_dir_key,
                    label_str
                )
                self.label_names.append(label_name)
                
                self.label_stcs[label_name] = label_stc

                # extract features for this ROI
                X, y, n_samples = extract_features(self.epochs, label_stc)

                vprint(f"X for label {label_name} is {X}")
                vprint(f"y for label {label_name} is {y}")
                # store X and y keyed by label_name
                self.label_Xs[label_name] = X
                self.label_ys[label_name] = y

                # store n_samples (assume same for all)
                self.n_samples = n_samples

        else:
            self.X, self.y, n_samples = extract_features(
                self.epochs,
                self.stcs
            )

    def classification(
        self, 
        mode: str
    ):
        """
        Run classification on the extracted features.

        Parameters
        ----------
        mode : str
            "individual" -> classify each ROI separately
            "combined"   -> concatenate all ROIs into a single feature matrix
        """

        if mode == "individual":
            if "individual" not in self.results:
                self.results["individual"] = {}
            
            for label_name in self.label_Xs:
                X = self.label_Xs[label_name]
                y = self.label_ys[label_name]

                logreg_res = logistic_regression(X, y, self.n_samples)
                self.results["individual"][label_name] = logreg_res
                
        elif mode == "combined":
            import numpy as np
            # combine all Xs along the feature axis (axis=1)
            vprint(f"self.label_Xs {self.label_Xs}")
            if self.label_Xs and self.label_ys:
                X_combined = np.concatenate(list(self.label_Xs.values()), axis=1)
                # y is assumed identical for all ROIs
                y_combined = list(self.label_ys.values())[0]
                logreg_res = logistic_regression(X_combined, y_combined, self.n_samples)
            else:
                logreg_res = logistic_regression(self.X, self.y, self.n_samples)
            
            self.results["combined"] = logreg_res

        else:
            raise ValueError("mode must be 'individual' or 'combined'")

        vprint(f"✅ Completed classification in '{mode}' mode")

    
    ###############################
    ## Custom class utilities ##
    ###############################

    def save_features(self, output_dir: str, subject_id: str):
        """
        Saves X and Y features with subject id.
        """

        base = Path.cwd()
        output = base / "exports" / sub_id / f"{sub_id}_features.npz"
        np.savez_compressed(out_path, X=self.X, y=self.y, subject=subject_id)
        print(f"Saved: {output}")


    def save(
        self, 
        subject_id: str | None = None, 
        items: list[str] | None = None
    ):
        """
        Save pipeline outputs to self.output_dir in a structured directory.

        Parameters
        ----------
        subject_id identifier (used in filenames and subdirectories).
        item : str or None, optional
            If given, only save this specific item 
            (e.g. "epochs", "stcs", "results", etc.). 
            If None, saves everything that exists.
        """
        if not hasattr(self, "output_dir"):
            raise AttributeError("Pipeline has no 'output_dir' attribute. Please set self.output_dir first.")
        if not subject_id:
            subject_id = self.subject_id

        subject_dir_exp = Path(self.output_dir) / subject_id
        subject_dir_exp.mkdir(parents=True, exist_ok=True)

        subdirs = {
            "raw": subject_dir_exp / "raw",
            "epochs": subject_dir_exp / "epochs",
            "evokeds": subject_dir_exp / "evokeds",
            "stcs": subject_dir_exp / "stcs",
            "label_stcs": subject_dir_exp / "label_stcs",
            "features": subject_dir_exp / "features",
            "label_features": subject_dir_exp / "label_features",
            "results": subject_dir_exp / "results",
        }

        for path in subdirs.values():
            path.mkdir(exist_ok=True)
        
        # creat sub-sub dirs per label
        for label_name in self.label_names:
            
            label_stcs = subdirs["label_stcs"] / label_name
            label_features = subdirs["label_features"] / label_name
            
            label_stcs.mkdir(exist_ok=True)
            label_features.mkdir(exist_ok=True)

        # === Define save functions ===
        def save_raw():
            if self.cleaned_raw is not None:
                path = subdirs["raw"] / f"{subject_id}_cleaned_raw.fif"
                self.cleaned_raw.save(path, overwrite=True)

        def save_epochs():
            if self.epochs is not None:
                path = subdirs["epochs"] / f"{subject_id}_epochs_epo.fif"
                self.epochs.save(path, overwrite=True)

        def save_evokeds():
            if self.evokeds is not None:
                for i, evoked in enumerate(self.evokeds):
                    path = subdirs["evokeds"] / f"{subject_id}_evoked_{i}_ave.fif"
                    evoked.save(path, overwrite=True)

        def save_stcs():
            if self.stcs is not None:
                for i, stc in enumerate(self.stcs):
                    path = subdirs["stcs"] / f"{subject_id}_stc_{i}"
                    stc.save(str(path), overwrite=True)  # MNE expects a string for STC

        def save_label_stcs():
            """
            Save label-wise source estimates (STCs).
            Now self.label_stcs is a dict[label_name -> list of STCs].
            """
            if getattr(self, "label_stcs", None):
                for label_name, stcs in self.label_stcs.items():
                    label_dir = subdirs["label_stcs"] / label_name
                    label_dir.mkdir(exist_ok=True)
                    
                    for i, stc in enumerate(stcs):
                        path = label_dir / f"{subject_id}_label_stc_{i}"
                        stc.save(str(path), overwrite=True)

        def save_features():
            if self.X is not None and self.y is not None:
                np.save(subdirs["features"] / f"{subject_id}_X.npy", self.X)
                np.save(subdirs["features"] / f"{subject_id}_y.npy", self.y)

        def save_label_features():
            """
            Save the X and y features for each label (if ROI analysis) 
            under subdirs['label_features'].
            """
            if getattr(self, "label_Xs", None) and getattr(self, "label_ys", None):
                for label_name in self.label_Xs:
                    X = self.label_Xs[label_name]
                    y = self.label_ys[label_name]

                    np.save(subdirs["label_features"] / label_name / f"{subject_id}_X_{label_name}.npy", X)
                    np.save(subdirs["label_features"] / label_name / f"{subject_id}_y_{label_name}.npy", y)

        def save_results():
            """
            Save classification results. Handles both label-wise and combined results.
            """
            if getattr(self, "results", None):
                results_to_save = {}

                # Check if results are stored per-label
                for key, val in self.results.items():
                    if isinstance(val, dict):
                        # store each result as a sub-key to preserve structure
                        results_to_save[key] = val
                    else:
                        # in case you have a single combined result not in a dict
                        results_to_save[key] = val

                # Save as npz
                np.savez(subdirs["results"] / f"{subject_id}_results.npz", **results_to_save)

        # === Mapping item name → save function ===
        save_map = {
            "raw": save_raw,
            "epochs": save_epochs,
            "evokeds": save_evokeds,
            "stcs": save_stcs,
            "label_stcs": save_label_stcs,
            "features": save_features,
            "label_features": save_label_features,
            "results": save_results,
        }

        # === Perform saving ===
        if items is not None:
            for item in items:
                if item not in save_map:
                    valid_keys = ', '.join(save_map.keys())
                    raise ValueError(f"Invalid item '{item}'. Must be one of: {valid_keys}.")
                save_map[item]()
                print(f"✅ Saved '{item}' for participant '{subject_id}' to {subdirs[item]}")
        else:
            for key, fn in save_map.items():
                fn()
            print(f"✅ Saved all available outputs for participant '{subject_id}' to {subject_dir_exp}")

    def load(
        self, 
        subject_id: str | None = None,
        output_dir: str | None = None,
        items: list[str] | None = None
    ):
        """
        Load saved pipeline outputs from structured directories.

        Parameters
        ----------
        subject_id : str, optional
            Subject identifier used in folder names.
        output_dir : str, optional
            Base output directory where files were saved. Defaults to self.output_dir.
        items : list of str, optional
            List of items to load. Possible keys:
            ["raw", "epochs", "evokeds", "stcs", "labels", "features", "label_features", "results"]
            If None, loads everything found.
        """

        if subject_id is None:
            subject_id = getattr(self, "subject_id", None)
            if subject_id is None:
                raise ValueError("Must provide a subject_id to load data.")

        if output_dir is None:
            output_dir = getattr(self, "output_dir", None)
            if output_dir is None:
                raise ValueError("Must provide an output_dir to load data.")

        subject_dir_exp = Path(output_dir) / subject_id

        # Decide which items to load
        if items is None:
            items = [
                "raw", "epochs", "evokeds", "stcs", "label_stcs",
                "features", "label_features", "results"
            ]

        loaded_items = []

        # === Load functions mapping ===
        def load_raw():
            path = subject_dir_exp / "raw" / f"{subject_id}_cleaned_raw.fif"
            if path.exists():
                self.cleaned_raw = mne.io.read_raw_fif(path, preload=True)
                
                loaded_items.append("raw")

        def load_epochs():
            path = subject_dir_exp / "epochs" / f"{subject_id}_epochs_epo.fif"
            if path.exists():
                self.epochs = mne.read_epochs(path, preload=True)
                
                loaded_items.append("epochs")

        def load_evokeds():
            evokeds_dir = subject_dir_exp / "evokeds"
            if evokeds_dir.exists():
                self.evokeds = []
                for file in sorted(evokeds_dir.glob(f"{subject_id}_evoked_*.fif")):
                    self.evokeds.append(mne.read_evokeds(file)[0])  # list of Evokeds

                loaded_items.append("evokeds")

        def load_stcs():
            stcs_dir = subject_dir_exp / "stcs"
            if stcs_dir.exists():
                self.stcs = []
                for file in sorted(stcs_dir.glob(f"{subject_id}_stc_*")):
                    self.stcs.append(mne.read_source_estimate(str(file)))

                loaded_items.append("stcs")

        def load_label_stcs():
            labels_dir = subject_dir_exp / "label_stcs"
            vprint(f"labels_dir {labels_dir}")

            if labels_dir.exists():
                self.label_stcs = {}
                self.label_names = []

                # Iterate over subdirectories (one per label)
                for label_dir in sorted(labels_dir.iterdir()):
                    vprint(f"label_dir {label_dir}")
                    if label_dir.is_dir():
                        label_name = label_dir.name
                        vprint(f"appending label_name {label_name}")

                        label_stcs_list = []
                        # Load all STCs belonging to this label
                        for file in sorted(label_dir.glob(f"{subject_id}_label_stc_*")):
                            stc = mne.read_source_estimate(str(file))
                            label_stcs_list.append(stc)

                        # store in dict
                        self.label_stcs[label_name] = label_stcs_list
                        self.label_names.append(label_name)

                vprint(f"Loaded label STCs for {len(self.label_stcs)} labels: {list(self.label_stcs.keys())}")
                loaded_items.append("label_stcs")


        def load_features():
            features_dir = subject_dir_exp / "features"
            X_path = features_dir / f"{subject_id}_X.npy"
            y_path = features_dir / f"{subject_id}_y.npy"
            if X_path.exists() and y_path.exists():
                self.X = np.load(X_path)
                self.y = np.load(y_path)

                loaded_items.append("features")

        def load_label_features():
            features_dir = subject_dir_exp / "label_features"
            if features_dir.exists():
                self.label_Xs = {}
                self.label_ys = {}
                # Iterate over subdirectories (one per label)
                for label_dir in sorted(features_dir.iterdir()):
                    if label_dir.is_dir():
                        label_name = label_dir.name
                        X_file = label_dir / f"{subject_id}_X_{label_name}.npy"
                        y_file = label_dir / f"{subject_id}_y_{label_name}.npy"
                        if X_file.exists() and y_file.exists():
                            self.label_Xs[label_name] = np.load(X_file)
                            self.label_ys[label_name] = np.load(y_file)

                loaded_items.append("label_features")

        def load_results():
            results_path = subject_dir_exp / "results" / f"{subject_id}_results.npz"
            if results_path.exists():
                npz = np.load(results_path, allow_pickle=True)
                self.results = {key: npz[key].item() if npz[key].dtype == object else npz[key] for key in npz}

                loaded_items.append("results")

        load_map = {
            "raw": load_raw,
            "epochs": load_epochs,
            "evokeds": load_evokeds,
            "stcs": load_stcs,
            "labels": load_label_stcs,
            "features": load_features,
            "label_features": load_label_features,
            "results": load_results
        }

        for item in items:
            if item in load_map:
                load_map[item]()

        print(f"✅ Loaded items {loaded_items} for participant '{subject_id}' from {subject_dir_exp}")

    ###############################
    ## Custom plotting functions ##
    ###############################
    def _plot_accuracy(
        self
    ):
        if not self.stcs and self.results:
            raise KeyError("No stcs or results in pipeline object.")
        plot_accuracy(
            self.stcs[0].times,
            self.results['accuracy'],
            f"Accuracy of classification on {self.results['n_classes']} classes"
        )


"""
Functions.
"""
def clean(
    path: str,
    plot: bool = False,
    verbose: bool = True
):
    """

    """
    raw = mne.io.read_raw_fif(path, preload=True)

    if plot:
        vprint(f"plotting")
        fig = raw.plot()

        raw.compute_psd().plot()

    # filter signals (lowpass, highpass)
    raw.filter(h_freq=40,l_freq=0);

    if plot:
        raw.compute_psd().plot()

    return raw


def events_epoch_evoke(
    raw,
    event_id_dict
):

    min_duration = 2 / raw.info['sfreq']  # ignore events shorter than 1 sample

    events = mne.find_events(raw, min_duration=min_duration)

    vprint(f"Events shape: {events.shape}")

    # creating new events

    new_events = mod_events(events)

    # include a check which checks the event_id_dict occurence in the event


    # epoch the data
    epochs = mne.Epochs(
        raw,
        events=new_events,
        event_id=event_id_dict,
        tmin=-0.2, tmax=0.55, # We take from 200 ms before stimuli presentation to 550 ms after = 750 ms epoch in total
        baseline=(-0.2, 0), # we baselin correct using the interval -.2 to 0 (0 is stimuli)
        preload=True
    )

    # create evokeds across
    evokeds = list()
    for event in epochs.event_id:
        evokeds.append(epochs[event].average())

    return epochs, evokeds

def check_event_id_dict(events, event_id_dict):
    """
    Check which event IDs in event_id_dict exist in events[:, 2], 
    and return a filtered event_id_dict.

    Parameters
    ----------
    events : np.ndarray
        Array of shape (n_events, 3), where column 2 contains event IDs.
    event_id_dict : dict
        Mapping of event names to integer IDs.

    Returns:
        filtered_event_id_dict : dict
            Event ID dict containing only keys whose values were found in events[:, 2].
        any_found : bool
            True if at least one event ID was found in events[:, 2], False otherwise.
    """
    # Extract the third column (index 2) and convert to a set for fast lookup
    event_ids_in_events = set(events[:, 2])

    # Filter the event_id_dict
    filtered_event_id_dict = {
        key: val for key, val in event_id_dict.items() if val in event_ids_in_events
    }

    # Check if at least one event ID was found
    any_found = len(filtered_event_id_dict) > 0

    return filtered_event_id_dict, any_found

def source_reconstruction(
    evokeds,
    epochs,
    raw,
    trans_path,
    src_path,
    bem_path,
    plot: bool = True
):

    info = evokeds[0].info

    # create solution for forward model (leadfield matrix)
    fwd = mne.make_forward_solution(
                            info, trans_path,
                            src_path, bem_path)

    # create inverse model
    noise_cov = mne.compute_covariance(epochs, tmin=None, tmax=0)
    noise_cov.plot(raw.info)

    inverse_operator = mne.minimum_norm.make_inverse_operator(epochs.info, fwd,
                                                            noise_cov)

    # Do minimum norm estimation
    stcs = mne.minimum_norm.apply_inverse_epochs(
        epochs, 
        inverse_operator,   # this is required
        lambda2=1.0,
        method='MNE'
    )

    return stcs

def extract_roi(
    stcs,
    subjects_dir_path: str,
    subject_dir_key: str,
    label_path: str
):
    """
    Extracts the source data for a region of interest defined by an extracted label.

    Returns:
        label_stcs (list[stc]):
        label.name (str):
    """

    labels = mne.read_labels_from_annot(subject_dir_key, subjects_dir=subjects_dir_path)

    label = mne.read_label(label_path)

    def extract_label(label, stcs):
        label_stcs = list()
        for stc in stcs:
            label_stcs.append(stc.in_label(label))
            
        return label_stcs

    label_stcs = extract_label(label, stcs)

    return label_stcs, label.name

def extract_features(epochs, stcs):
    y = epochs.events[:, 2]

    n_events = len(y)
    n_samples = stcs[0].data.shape[1]
    n_label_vertices = stcs[0].data.shape[0]

    vprint(f"n_sample {n_samples}")
    vprint(f"n_label_vertices {n_label_vertices}")
    vprint(f"n_events {n_events}")

    X = np.zeros(shape=(n_events, n_label_vertices, n_samples))

    vprint("assign data to X")

    for event_index in range(n_events):
        vprint(f"event_index {event_index}")
        stc_data = stcs[event_index].data.copy()  # <-- crucial fix
        print(
        f"[{event_index}] stc_data.shape={stc_data.shape}, "
        f"X slice shape={(X[event_index].shape)}, "
        f"type={type(stc_data)}, dtype={stc_data.dtype}"
        )
        X[event_index, :, :] = stc_data

    vprint("assigned all data")

    return X, y, n_samples


def logistic_regression(
    X,
    y,
    n_samples
):
    # initialize placeholders for results
    scores_list_samples = [None] * n_samples
    y_pred_all = np.zeros((n_samples, len(y)))   # shape: (time_points, n_trials)

    classes = np.unique(y) # how many classes are predicting
    n_classes = len(classes)
    print(f"n_classes {n_classes}")
    y_prob_all = np.zeros((n_samples, len(y), n_classes))  # optional


    sc = StandardScaler()

    for sample_index in range(n_samples):
        vprint(f"Fitting Sample {sample_index}")
        this_X = X[:, :, sample_index]
        this_X_std = sc.fit_transform(this_X) ## standardise the data
        logr = LogisticRegression(C=1e-3)
        vprint(f"Cross val accuracy fit:")
        scores_list_samples[sample_index] = np.mean(cross_val_score(logr,
                                                                    this_X_std,
                                                                    y,
                                                            cv=StratifiedKFold()))

        # predicted labels
        vprint(f"Cross val pred fit:")
        y_pred_all[sample_index, :] = cross_val_predict(logr, this_X_std, y, cv=StratifiedKFold())
        
        # predicted probabilities
        vprint(f"Cross val prob fit:")
        y_prob_all[sample_index, :, :] = cross_val_predict(logr, this_X_std, y, cv=StratifiedKFold(), method='predict_proba')

        vprint(f"Ran all logistic fittings")


    results_dict = {
        "accuracy": scores_list_samples,
        "y_pred": y_pred_all,
        "y_prob": y_prob_all,
        "n_classes": n_classes
    }
    return results_dict

def mod_events(
    events
):
    events_mod = np.array(events)  # ensure it's a numpy array

    valid_targets = [10, 12, 14, 16]

    for i in range(len(events_mod) - 3):  # stop 3 before end to avoid index error
        current_val = events_mod[i, 2]
        if current_val in [1, 3]:
            target_val = events_mod[i + 3, 2]
            if target_val not in valid_targets:
                raise ValueError(f"Invalid target value {target_val} at index {i+3}")
            events_mod[i, 2] = 200 + target_val

    vprint(f"Modded events 0:12")
    vprint(f"{events_mod[0:12]}")
    

    return events_mod

