# json annotation file to img annotation
import json
import cv2
import glob
import numpy as np
import os

splits = ["train","test","val"]
for split in splits:

    json_path = '../data/raw_data/Br35H-Mask-RCNN/'+split+'/annotations_'+ split +'.json'
    anno_directory = '../data/annotation_resized/' + split +'/'
    data_directory = '../data/resized/' + split +'/'
    if os.path.exists(anno_directory) == False:
        os.makedirs(anno_directory)
    if os.path.exists(data_directory) == False:
        os.makedirs(data_directory)
    # read json annotation file
    with open(json_path) as json_file:
        data = json.load(json_file)

    # loading images
    images_path = "../data/raw_data/Br35H-Mask-RCNN/" + split +"/"
    images = glob.glob(images_path + "*.jpg")

    for img in images:
        img = str(img).replace("\\","/")
        image = cv2.imread(img)
        dimensions = image.shape
        file_name = str(img).replace("../data/raw_data/Br35H-Mask-RCNN/" + split +"/", "")
        file_name = file_name.replace(".jpg", "")
        tmp = np.zeros(dimensions).astype('uint8')
        for d in data:
            if file_name == data[d]['filename'].replace(".jpg",""):
                if len(data[d]['regions'][0]['shape_attributes']) == 3:
                    x_pixels = data[d]['regions'][0]['shape_attributes']['all_points_x']
                    y_pixels = data[d]['regions'][0]['shape_attributes']['all_points_y']
                    pts = []
                    for i in range(len(x_pixels)):
                        pts.append([x_pixels[i], y_pixels[i]])
                    ptss = np.array(pts)
                    ptss = ptss.reshape((-1, 1, 2))
                    isClosed = True
                    tmp = cv2.fillPoly(tmp, [ptss], (255,255,255))
                elif len(data[d]['regions'][0]['shape_attributes']) == 6:
                    center_coordinates = (data[d]['regions'][0]['shape_attributes']['cx'],
                                            data[d]['regions'][0]['shape_attributes']['cy'])
                    axesLength = (int(data[d]['regions'][0]['shape_attributes']['rx']),
                                    int(data[d]['regions'][0]['shape_attributes']['ry']))
                    angle = data[d]['regions'][0]['shape_attributes']['theta']
                    startAngle = 0
                    endAngle = 360
                    tmp = cv2.ellipse(tmp,
                                        center_coordinates,
                                        axesLength,
                                        angle,
                                        startAngle,
                                        endAngle,
                                        (255,255,255),
                                        thickness=-1)
        img_resized = cv2.resize(image, (256, 256))
        annotation_resized = cv2.resize(tmp, (256, 256))
        cv2.imwrite(anno_directory + str(file_name) + ".png", annotation_resized.astype('uint8'))
        cv2.imwrite(data_directory + str(file_name) + ".png", img_resized.astype('uint8'))
   
