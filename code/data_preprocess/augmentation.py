# -*- coding: utf-8 -*-
"""
Created on Wed Dec 22 00:37:44 2021

@author: Arya
"""

import cv2
import glob
import os
import random
import numpy as np

splits = ["train","test","val"]
augmentation_type = ["raw", "vertical_flip", "horizontal_flip", "rotation180", "random_rotation", "random_brightness", 
                     "random_contrast", "random_saturation", "random_hue", "gaussian_noise", "gaussian_blur", "motion_blur", "elastic_transform"]
for split in splits:
   aug_anno_path = '../data/aug_annotation/' + split +'/'
   aug_data_path = '../data/aug_data/' + split +'/'
   if os.path.exists(aug_anno_path) == False:
      os.makedirs(aug_anno_path)
   if os.path.exists(aug_data_path) == False:
      os.makedirs(aug_data_path)

   # loading images
   anno_directory = '../data/annotation_resized/' + split +'/'
   data_directory = '../data/resized/' + split +'/'
   images = glob.glob(data_directory + "*.png")
   annotations = glob.glob(anno_directory + "*.png")
   
   for i in range(len(images)):
      img = images[i]
      anno = annotations[i]
      file_name = img.split("\\")[-1].split(".")[0]
      anno_file_name = anno.split("\\")[-1].split(".")[0]
      assert file_name == anno_file_name
      
      image = cv2.imread(img)
      annotation = cv2.imread(anno)

      if "raw" in augmentation_type:
         cv2.imwrite(aug_data_path + str(file_name) + "_0.png", image.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_0.png", annotation.astype('uint8'))
         
      if "vertical_flip" in augmentation_type:
         image_aug = cv2.flip(image, 0)
         annotation_aug = cv2.flip(annotation, 0)
         cv2.imwrite(aug_data_path + str(file_name) + "_1.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_1.png", annotation_aug.astype('uint8'))
      
      if "horizontal_flip" in augmentation_type:
         image_aug = cv2.flip(image, 1)
         annotation_aug = cv2.flip(annotation, 1)
         cv2.imwrite(aug_data_path + str(file_name) + "_2.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_2.png", annotation_aug.astype('uint8'))
      
      if "rotation180" in augmentation_type:
         image_aug = cv2.flip(image, -1)
         annotation_aug = cv2.flip(annotation, -1)
         cv2.imwrite(aug_data_path + str(file_name) + "_3.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_3.png", annotation_aug.astype('uint8'))
         
      if "random_rotation" in augmentation_type:
         angle = random.uniform(-30, 30)
         center = (128, 128)
         M = cv2.getRotationMatrix2D(center, angle, 1.0)
         image_aug = cv2.warpAffine(image, M, (256, 256))
         annotation_aug = cv2.warpAffine(annotation, M, (256, 256))
         cv2.imwrite(aug_data_path + str(file_name) + "_4.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_4.png", annotation_aug.astype('uint8'))
      
      if "random_brightness" in augmentation_type:
         factor = random.uniform(0.5, 1.5)
         hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
         hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
         image_aug = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
         cv2.imwrite(aug_data_path + str(file_name) + "_5.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_5.png", annotation.astype('uint8'))
         
      if "random_contrast" in augmentation_type:
         factor = random.uniform(0.5, 1.5)
         mean = np.mean(image, axis=(0, 1))
         image_aug = np.clip((image - mean) * factor + mean, 0, 255).astype(np.uint8)
         cv2.imwrite(aug_data_path + str(file_name) + "_6.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_6.png", annotation.astype('uint8'))
         
      if "random_saturation" in augmentation_type:
         factor = random.uniform(0.5, 1.5)
         hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
         hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
         image_aug = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
         cv2.imwrite(aug_data_path + str(file_name) + "_7.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_7.png", annotation.astype('uint8'))
      
      if "random_hue" in augmentation_type:
         factor = random.uniform(-30, 30)
         hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
         hsv[:, :, 0] = (hsv[:, :, 0] + factor) % 180
         image_aug = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
         cv2.imwrite(aug_data_path + str(file_name) + "_8.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_8.png", annotation.astype('uint8'))
      
      if "gaussian_noise" in augmentation_type:
         noise = np.random.normal(0, 25, image.shape).astype(np.uint8)
         image_aug = cv2.add(image, noise)
         cv2.imwrite(aug_data_path + str(file_name) + "_9.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_9.png", annotation.astype('uint8'))
         
      if "gaussian_blur" in augmentation_type:
         image_aug = cv2.GaussianBlur(image, (5, 5), 0)
         cv2.imwrite(aug_data_path + str(file_name) + "_10.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_10.png", annotation.astype('uint8'))
      
      if "motion_blur" in augmentation_type:
         kernel = np.zeros((15, 15))
         kernel[int((15-1)/2), :] = np.ones(15)
         kernel = kernel / 15
         image_aug = cv2.filter2D(image, -1, kernel)
         cv2.imwrite(aug_data_path + str(file_name) + "_11.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_11.png", annotation.astype('uint8'))
      
      if "elastic_transform" in augmentation_type:
         random_state = np.random.RandomState(None)
         shape = image.shape[:2]

         dx = random_state.rand(*shape) * 2 - 1
         dy = random_state.rand(*shape) * 2 - 1
         
         dx = cv2.GaussianBlur(dx, (0, 0), 30) * 300
         dy = cv2.GaussianBlur(dy, (0, 0), 30) * 300
         
         x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
         map_x = (x + dx).astype(np.float32)
         map_y = (y + dy).astype(np.float32)
         
         image_aug = cv2.remap(image, map_x, map_y, 
                                 interpolation=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
         
         annotation_aug = cv2.remap(annotation, map_x, map_y,
                                    interpolation=cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_REFLECT_101)

         cv2.imwrite(aug_data_path + str(file_name) + "_12.png", image_aug.astype('uint8'))
         cv2.imwrite(aug_anno_path + str(file_name) + "_12.png", annotation_aug.astype('uint8'))