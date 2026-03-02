import os
import tensorflow as tf
import matplotlib.pyplot as plt

from qc4bias.segmentation.loss.tf_losses import weighted_bce_dice_loss, dice_loss_metric
from qc4bias.segmentation.models.dfcnn2d import get_seg_model

def train_seg_model(folder_current_step, train_gen, val_gen, n_classes, num_epochs):
        
        
    # Define CNN object, compile with loss & optimizer
        model_On5 = get_seg_model(k=36, n_classes=n_classes, img_shape= (128,128,3))
        
        model_On5.compile(optimizer=tf.keras.optimizers.Adam(lr=0.001, decay=1e-5), loss=weighted_bce_dice_loss, metrics=[dice_loss_metric])
        
        # Define a place in the folder to save the best weights according to val set 
        save_best_model_path = os.path.join(folder_current_step, 'Weights/CNN_best_val.hdf5')
        
        cp = tf.keras.callbacks.ModelCheckpoint(filepath=save_best_model_path, monitor='val_dice_loss_metric', save_best_only=True,
                                        verbose=1)
                                        
        # Entrainement du réseau
        history = model_On5.fit_generator(generator=train_gen,
                        epochs=num_epochs,
                        validation_data=val_gen,
                        callbacks=[cp])
        
                
        save_final_model_path = os.path.join(folder_current_step, 'Weights/CNN_final.h5')
        model_On5.save_weights(save_final_model_path)
        model_On5.load_weights(save_best_model_path)
        
        # Now Save training curve
        
        save_training_curve(history, os.path.join(folder_current_step, 'Plots/training_curve.png'))

        return model_On5

def save_training_curve(history, save_path):
    """
    Saves the training curve from the history object to a PNG file.

    Parameters:
    history (History): The history object returned by model.fit() or model.fit_generator().
    save_path (str): The path where the plot image will be saved.
    """
    # Extract loss and validation loss from history
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    # If using custom metrics, extract them similarly
    dice_loss_metric = history.history.get('dice_loss_metric')
    val_dice_loss_metric = history.history.get('val_dice_loss_metric')
    
    epochs = range(1, len(loss) + 1)

    # Plot training and validation loss
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, loss, 'b', label='Training Loss')
    plt.plot(epochs, val_loss, 'r', label='Validation Loss')
    
    # Plot custom metrics if they exist
    if dice_loss_metric and val_dice_loss_metric:
        plt.plot(epochs, dice_loss_metric, 'g', label='Training Dice Loss Metric')
        plt.plot(epochs, val_dice_loss_metric, 'm', label='Validation Dice Loss Metric')

    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Save plot to file
    plt.savefig(save_path)
    plt.close()

# Example usage:
# save_training_curve(history, 'path/to/save/training_curve.png')
