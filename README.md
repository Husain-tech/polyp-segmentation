This project compares three ways to find polyps in colonoscopy images from Kvasir-SEG. The first uses where polyps usually appear in the training images. The second uses the colour of each pixel. The third also uses nearby colours and the pixel’s position.

To run the experiment, install Python 3.12 and open a terminal in the folder containing experiment.py. Run these commands in order:

python -m pip install -r requirements.txt
python experiment.py

The first run downloads the dataset, so you need an internet connection. The script prints the results and saves two figures in the same folder. scores.png compares the three methods. cases.png shows example images, the reference masks and the model’s predictions.
