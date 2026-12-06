from __future__ import print_function
import sys
import cv2 as cv
img = None
templ = None
image_window = "Source Image"
result_window = "Result window"

def main(argv):
    if (len(sys.argv) < 2):
        print('Not enough parameters')
        print('Usage:\ntask.py <image_name> <template_name>')
        return -1
    
    img = cv.imread(sys.argv[1], cv.IMREAD_COLOR)
    templ = cv.imread(sys.argv[2], cv.IMREAD_COLOR)
    
    if ((img is None) or (templ is None)):
        print('Can\'t read one of the images')
        return -1
    
    
    cv.namedWindow( image_window, cv.WINDOW_AUTOSIZE )
    cv.namedWindow( result_window, cv.WINDOW_AUTOSIZE )

    result = cv.matchTemplate(img, templ, cv.TM_CCORR_NORMED)
    _, max_score, _, max_loc = cv.minMaxLoc(result)

    x, y = max_loc
    h, w = templ.shape[:2]

    img_display = img.copy()
    cv.rectangle(img_display, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)

    result_display = cv.normalize(result, None, 0, 1, cv.NORM_MINMAX)
    cv.rectangle(result_display,(x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)

    cv.imshow(image_window, img_display)
    cv.imshow(result_window, result_display)
    cv.waitKey(0)
    return 0
    

if __name__ == "__main__":
    main(sys.argv[1:])