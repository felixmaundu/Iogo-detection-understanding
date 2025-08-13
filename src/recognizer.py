import os
import numpy as np
from PIL import Image
import joblib
from sklearn.neighbors import KNeighborsClassifier
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader


class LogoDataset(Dataset):
    def __init__(self, root_dir: str, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.labels = []
        self.class_to_idx = {}

        for idx, class_name in enumerate(sorted(os.listdir(root_dir))):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            self.class_to_idx[class_name] = idx
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append(os.path.join(class_dir, fname))
                    self.labels.append(idx)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


class FeatureExtractor(nn.Module):
    def __init__(self, device: str = 'cpu'):
        super().__init__()
        self.device = device
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.model = nn.Sequential(*list(backbone.children())[:-1]).to(self.device)
        self.model.eval()

    def extract(self, images: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            feats = self.model(images.to(self.device))
        feats = feats.view(feats.size(0), -1)
        return feats.cpu().numpy()


class LogoRecognizer:
    def __init__(self, device: str = 'cpu', k: int = 3, img_size: int = 224):
        self.device = device
        self.k = k
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        self.extractor = FeatureExtractor(device)
        self.knn = KNeighborsClassifier(n_neighbors=self.k)
        self.X = None
        self.y = None
        self.idx_to_class = {}

    def fit(self, data_dir: str, batch_size: int = 16):
        dataset = LogoDataset(data_dir, transform=self.transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        feats_list = []
        labels_list = []
        for imgs, labs in loader:
            feats = self.extractor.extract(imgs)
            feats_list.append(feats)
            labels_list.extend(labs.numpy())
        self.X = np.vstack(feats_list)
        self.y = np.array(labels_list)
        self.knn.fit(self.X, self.y)

        self.idx_to_class = {idx: cls for cls, idx in dataset.class_to_idx.items()}
        print(f"Trained on {len(self.y)} samples across {len(self.idx_to_class)} classes.")

    def predict(self, image_path: str) -> str:
        image = Image.open(image_path).convert('RGB')
        img_t = self.transform(image).unsqueeze(0)
        feat = self.extractor.extract(img_t)
        pred_idx = self.knn.predict(feat)[0]
        return self.idx_to_class.get(pred_idx, "<unknown>")

    def update(self, image_path: str, true_label: str):
        image = Image.open(image_path).convert('RGB')
        feat = self.transform(image).unsqueeze(0)
        feat = self.extractor.extract(feat)

        if true_label not in self.idx_to_class.values():
            new_idx = max(self.idx_to_class.keys(), default=-1) + 1
            self.idx_to_class[new_idx] = true_label
            lbl_idx = new_idx
        else:
            lbl_idx = {v: k for k, v in self.idx_to_class.items()}[true_label]

        if self.X is None:
            self.X = feat
            self.y = np.array([lbl_idx])
        else:
            self.X = np.vstack([self.X, feat])
            self.y = np.append(self.y, lbl_idx)

        self.knn.fit(self.X, self.y)
        print(f"Updated model: total samples = {len(self.y)}")

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            'knn': self.knn,
            'idx_to_class': self.idx_to_class,
            'X': self.X,
            'y': self.y
        }
        joblib.dump(state, path)

    def load(self, path: str):
        state = joblib.load(path)
        self.knn = state['knn']
        self.idx_to_class = state['idx_to_class']
        self.X = state['X']
        self.y = state['y']
