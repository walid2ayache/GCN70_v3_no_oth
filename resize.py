import os
from PIL import Image
import glob

img_size = 512


def resize_image(image):
    image = Image.open(image).convert('L')
    image.thumbnail((img_size, img_size))
    return image


def resize_images(sourcedir, destdir):
    print("\n\n---reading directory " + sourcedir + "---\n")
    filecnt = 1
    for filename in glob.glob(sourcedir + '/*'):
        image = resize_image(filename)
        image.save(os.path.join(destdir, f"{filecnt}.png"))
        filecnt += 1
    print("\n\n--saved in " + destdir + "--\n")


if __name__ == '__main__':
    sourcedir = '/kaggle/working/ECG_images/train/NOR'
    destdir = '/kaggle/working/ECG_resized/NOR'
    os.makedirs(destdir, exist_ok=True)
    resize_images(sourcedir, destdir)
