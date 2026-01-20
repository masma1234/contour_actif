import tkinter as tk
from tkinter import filedialog
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color
from skimage.segmentation import morphological_chan_vese
from skimage.draw import disk
from skimage.measure import find_contours

# Fonctions de traitement  
def init_circle(shape, radius_ratio=0.3):
    if len(shape) == 3:
        h, w = shape[:2]  # Prendre seulement les dimensions spatiales
    else:
        h, w = shape
    
    mask = np.zeros((h, w), dtype=bool)
    center_h, center_w = h // 2, w // 2
    radius = int(radius_ratio * min(h, w) / 2)
    rr, cc = disk((center_h, center_w), radius)
    
    # S'assurer que les indices sont dans les limites
    valid = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    mask[rr[valid], cc[valid]] = 1
    return mask

def extract_contour(mask):
    contours = find_contours(mask, 0.5)
    if len(contours) == 0:
        raise ValueError("Aucun contour trouvé")
    return contours[0]

def reparametrize_contour(contour, M=200):
    x, y = contour[:,1], contour[:,0]
    ds = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    s = np.concatenate(([0], np.cumsum(ds)))
    s_new = np.linspace(0, s[-1], M)
    x_new = np.interp(s_new, s, x)
    y_new = np.interp(s_new, s, y)
    return x_new + 1j*y_new

def fourier_descriptors(z):
    return np.abs(np.fft.fft(z))

# Interface graphique
class ContourGUI:
    def __init__(self, root):
        self.root = root
        root.title("Segmentation par Contours Actifs & Descripteurs de Fourier")

        self.img = None
        self.img_gray = None  # Nouveau : stocker l'image en niveaux de gris
        self.mask = None
        self.z = None
        self.FD = None

        tk.Button(root, text="Charger Image", command=self.load_image).pack(pady=5)
        tk.Button(root, text="Initialiser Contour (Cercle)", command=self.init_contour).pack(pady=5)
        tk.Button(root, text="Lancer Segmentation", command=self.run_segmentation).pack(pady=5)
        tk.Button(root, text="Afficher Spectre de Fourier", command=self.show_fourier).pack(pady=5)
        tk.Button(root, text="Sauvegarder Résultats", command=self.save_results).pack(pady=5)

    def load_image(self):
        path = filedialog.askopenfilename()
        if not path:
            return
        try:
            self.img = io.imread(path)
            print(f"Image chargée - Shape: {self.img.shape}, Type: {self.img.dtype}")
            
            # Convertir en niveaux de gris
            if self.img.ndim == 3:
                if self.img.shape[2] == 4:
                    # Image RGBA - convertir en RGB d'abord
                    self.img_gray = color.rgba2rgb(self.img)
                    self.img_gray = color.rgb2gray(self.img_gray)
                elif self.img.shape[2] == 3:
                    # Image RGB
                    self.img_gray = color.rgb2gray(self.img)
                else:
                    # Image multicanaux (plus de 4 canaux)
                    self.img_gray = np.mean(self.img, axis=2)
            else:
                # Image déjà en niveaux de gris
                self.img_gray = self.img
            
            plt.imshow(self.img_gray, cmap='gray')
            plt.title("Image chargée (niveaux de gris)")
            plt.axis("off")
            plt.show()
        except Exception as e:
            print(f"Erreur de chargement : {e}")

    def init_contour(self):
        if self.img_gray is None:
            print("Erreur : Veuillez d'abord charger une image.")
            return
        
        try:
            self.mask = init_circle(self.img_gray.shape)
            plt.imshow(self.img_gray, cmap='gray')
            plt.contour(self.mask, [0.5], colors='r')
            plt.title("Contour initial")
            plt.axis("off")
            plt.show()
        except Exception as e:
            print(f"Erreur lors de l'initialisation du contour : {e}")

    def run_segmentation(self):
        if self.img_gray is None:
            print("Erreur : Veuillez d'abord charger une image.")
            return
        
        if self.mask is None:
            self.mask = init_circle(self.img_gray.shape)
        
        try:
            self.mask = morphological_chan_vese(
                self.img_gray, num_iter=200,
                init_level_set=self.mask,
                smoothing=2
            )
            
            contour = extract_contour(self.mask)
            self.z = reparametrize_contour(contour)
            
            plt.imshow(self.img_gray, cmap='gray')
            plt.plot(np.real(self.z), np.imag(self.z), 'r', linewidth=2)
            plt.title("Contour final")
            plt.axis("off")
            plt.show()
        except Exception as e:
            print(f"Erreur lors de la segmentation : {e}")

    def show_fourier(self):
        if self.z is None:
            print("Erreur : Veuillez d'abord lancer la segmentation.")
            return
        
        try:
            self.FD = fourier_descriptors(self.z)
            plt.figure(figsize=(8,4))
            plt.stem(self.FD[:len(self.FD)//2])
            plt.title("Module du spectre de Fourier")
            plt.xlabel("k")
            plt.ylabel("|a_k|")
            plt.grid(True)
            plt.show()
        except Exception as e:
            print(f"Erreur lors de l'affichage du spectre : {e}")

    def save_results(self):
        if self.z is None:
            print("Erreur : Aucun résultat à sauvegarder.")
            return
        
        try:
            np.save("contour_final.npy", self.z)
            if self.FD is not None:
                np.save("fourier_descriptors.npy", self.FD)
            print("Résultats sauvegardés ✔")
        except Exception as e:
            print(f"Erreur lors de la sauvegarde : {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = ContourGUI(root)
    root.mainloop()