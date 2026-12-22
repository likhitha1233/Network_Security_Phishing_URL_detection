class NetworkModel:
    def __init__(self, preprocessor, model):
        self.preprocessor = preprocessor
        self.model = model

    def predict(self, x):
        x_transform = self.preprocessor.transform(x)
        return self.model.predict(x_transform)
