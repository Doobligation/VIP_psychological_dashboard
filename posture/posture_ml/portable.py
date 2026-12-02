"""Version-independent inference for the supplied StandardScaler + logistic model."""
import json
import numpy as np

class PortablePostureModel:
    def __init__(self, path):
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        self.features = data['features']
        for key in ('mean', 'scale', 'coef', 'intercept', 'classes'):
            setattr(self, key, np.asarray(data[key]))

    def predict(self, rows):
        x = np.asarray(rows[self.features], dtype=float)
        scores = ((x-self.mean)/self.scale) @ self.coef.T + self.intercept
        return self.classes[np.argmax(scores, axis=1)]


def export_model(model_path, metadata_path, output_path):
    """Run in the sklearn environment used to train a replacement posture model."""
    import hashlib
    from pathlib import Path
    import joblib
    model = joblib.load(model_path)
    scaler, classifier = model.steps[0][1], model.steps[-1][1]
    metadata = json.loads(Path(metadata_path).read_text())
    result = dict(features=metadata['selected_model']['features'],
                  mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                  coef=classifier.coef_.tolist(), intercept=classifier.intercept_.tolist(),
                  classes=classifier.classes_.tolist(),
                  source_sha256=hashlib.sha256(Path(model_path).read_bytes()).hexdigest())
    Path(output_path).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Export the fitted posture scaler and logistic regression as JSON')
    p.add_argument('model'); p.add_argument('metadata'); p.add_argument('output')
    args = p.parse_args()
    export_model(args.model, args.metadata, args.output)
