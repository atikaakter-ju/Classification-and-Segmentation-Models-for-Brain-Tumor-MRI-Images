# -*- coding: utf-8 -*-
"""
Created on Tue Mar  8 19:49:32 2022

@author: DELL
"""


import tensorflow as tf # Imports tensorflow
#import tensorflow_addons as tfa
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers
from tensorflow.keras.layers import Dense, Activation, Flatten, Dropout, BatchNormalization,Embedding
from tensorflow.keras.layers import Conv2D, MaxPooling2D,LSTM,Bidirectional,Attention,Concatenate,GlobalAveragePooling2D
from tensorflow.keras import regularizers, optimizers,losses
from tensorflow.keras.metrics import Recall,Precision,AUC,TruePositives,TrueNegatives,FalseNegatives,FalsePositives, SpecificityAtSensitivity,SensitivityAtSpecificity
from tensorflow.keras.utils import plot_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.utils import to_categorical
from tensorflow.python.keras.utils import np_utils
from tensorflow.keras.applications.vgg19 import VGG19
from tensorflow.keras.applications.resnet_v2 import ResNet152V2

from tensorflow.keras.applications.efficientnet import EfficientNetB7


from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
from sklearn import tree
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd 
import matplotlib
import seaborn as sns
import sklearn
#import imblearn
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import time
import os
import sklearn.metrics as m
from glob import glob


train_image=[]
y_train=[]
test_image=[]
y_test=[]
img_shape = (128,128, 3)
train_dir="Training"
test_dir="Testing"
Name = "EfficientNetB7"
rel_dirname = os.path.dirname(__file__)
    
for dirname in os.listdir(os.path.join(rel_dirname, train_dir)):
        for filename in glob(os.path.join(rel_dirname, train_dir+'/'+dirname+'/*.jpg')):
             img = image.load_img(os.path.join(rel_dirname, filename),target_size=img_shape)
             img = image.img_to_array(img)
             img = img/255.0
             train_image.append(img)
             y_train.append(dirname)
x_train = np.array(train_image)
y_train = np.array(y_train)
y_train=to_categorical(y_train)
print(x_train.shape)
print(y_train.shape)
for dirname in os.listdir(os.path.join(rel_dirname, test_dir)):
        for filename in glob(os.path.join(rel_dirname, test_dir+'/'+dirname+'/*.jpg')):
             img = image.load_img(os.path.join(rel_dirname, filename),target_size=img_shape)
             img = image.img_to_array(img)
             img = img/255.0
             test_image.append(img)
             y_test.append(dirname)
x_test = np.array(test_image)
y_test = np.array(y_test)
y_test=to_categorical(y_test)

print(x_test.shape)
print(y_test.shape)
"""
classifier = ResNet152V2(
            include_top = False,input_shape=img_shape,
             weights='imagenet'
           )
fine_tune_at = 100
for layer in classifier.layers[:fine_tune_at]:
    layer.trainable = False
"""
# uncomment here 
classifier = EfficientNetB7(
            include_top = False,input_shape=img_shape,
             weights='imagenet'
           )
fine_tune_at = 500
for layer in classifier.layers[:fine_tune_at]:
    layer.trainable = False

# uncomment here 
"""
classifier = VGG19(
            include_top = False,input_shape=img_shape,
             weights='imagenet'
           )

fine_tune_at = 20
for layer in classifier.layers[:fine_tune_at]:
    layer.trainable = False
 """

model = Sequential()
model.add(classifier)
model.add(Flatten())
model.add(BatchNormalization())
model.add(Dense(256, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.25))
model.add(Dense(4, activation='softmax'))
print(model.summary())

model.compile (optimizer= keras.optimizers.Adam(),  loss=keras.losses.CategoricalCrossentropy() , metrics=['acc',Recall(),Precision(),AUC(),TruePositives(),TrueNegatives(),FalseNegatives(),FalsePositives()])
plot_model(model, to_file=Name+'.png',show_shapes= True , show_layer_names=True)

checkpoint_filepath = 'checkpoint.hdf5'
model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_filepath,
    save_weights_only=True,
    monitor='val_acc',
    mode='max',
    save_best_only=True,
    save_freq=5000)

early_stopping = EarlyStopping(
    monitor='val_acc', 
    patience=15, 
    min_delta=0.001, 
    mode='max',
    restore_best_weights=True
)


history = model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test), batch_size=64,callbacks=[model_checkpoint_callback, early_stopping])

plt.plot(history.history['acc'])
plt.plot(history.history['val_acc'])
plt.title('Model accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='lower left')
plt.savefig(Name+'acc.png')
plt.show()

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')
plt.savefig(Name+'loss.png')
plt.show()



model.save(Name+'.h5')

pd.DataFrame.from_dict(history.history).to_csv(Name+'.csv',index=False)
