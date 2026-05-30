"""
==============================================
Model Architectures
==============================================
Defines ANN, SimpleRNN, and LSTM models for
binary text classification.
==============================================
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, Embedding, Flatten,
    SimpleRNN, LSTM, Bidirectional,
    GlobalAveragePooling1D, BatchNormalization,
    SpatialDropout1D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau,
    TensorBoard
)
import os


def build_ann_model(vocab_size, embedding_dim=128, max_length=300):
    """
    Build ANN (Artificial Neural Network) baseline model.
    
    Architecture:
        Embedding → GlobalAveragePooling → Dense → Dropout → Dense → Output
    
    Purpose: Baseline model that treats text as bag-of-words.
    Cannot capture word order or sequential patterns.
    
    Parameters:
        vocab_size (int): Size of the vocabulary
        embedding_dim (int): Dimension of the embedding layer
        max_length (int): Maximum sequence length
    
    Returns:
        tf.keras.Model: Compiled ANN model
    """
    model = Sequential([
        # Embedding layer - converts word indices to dense vectors
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            name='embedding'
        ),
        
        # Average pooling to collapse sequence dimension
        # This is what makes it a "bag of words" approach
        GlobalAveragePooling1D(name='global_avg_pool'),
        
        # Dense hidden layers
        Dense(256, activation='relu', name='dense_1'),
        BatchNormalization(name='batch_norm_1'),
        Dropout(0.4, name='dropout_1'),
        
        Dense(128, activation='relu', name='dense_2'),
        BatchNormalization(name='batch_norm_2'),
        Dropout(0.3, name='dropout_2'),
        
        Dense(64, activation='relu', name='dense_3'),
        Dropout(0.2, name='dropout_3'),
        
        # Output layer - binary classification
        Dense(1, activation='sigmoid', name='output')
    ], name='ANN_Baseline')
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def build_simplernn_model(vocab_size, embedding_dim=128, max_length=300, rnn_units=64):
    """
    Build SimpleRNN model for sequence learning.
    
    Architecture:
        Embedding → SpatialDropout → SimpleRNN → Dropout → Dense → Output
    
    Purpose: Introduces sequential processing but suffers from
    vanishing gradient on long sequences (typical news articles).
    
    Parameters:
        vocab_size (int): Size of the vocabulary
        embedding_dim (int): Dimension of the embedding layer
        max_length (int): Maximum sequence length
        rnn_units (int): Number of SimpleRNN units
    
    Returns:
        tf.keras.Model: Compiled SimpleRNN model
    """
    model = Sequential([
        # Embedding layer
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            name='embedding'
        ),
        
        # Spatial dropout for regularization on embeddings
        SpatialDropout1D(0.3, name='spatial_dropout'),
        
        # SimpleRNN layer - processes sequences step by step
        # Limited memory: struggles with long sequences
        SimpleRNN(
            rnn_units,
            return_sequences=False,
            dropout=0.2,
            recurrent_dropout=0.2,
            name='simple_rnn'
        ),
        
        # Dense layers
        Dense(128, activation='relu', name='dense_1'),
        BatchNormalization(name='batch_norm_1'),
        Dropout(0.4, name='dropout_1'),
        
        Dense(64, activation='relu', name='dense_2'),
        Dropout(0.3, name='dropout_2'),
        
        # Output
        Dense(1, activation='sigmoid', name='output')
    ], name='SimpleRNN_Sequential')
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def build_lstm_model(vocab_size, embedding_dim=128, max_length=300, lstm_units=128):
    """
    Build LSTM (Long Short-Term Memory) model — Primary Model.
    
    Architecture:
        Embedding → SpatialDropout → LSTM(128) → Dropout → Dense → Output
    
    Purpose: Primary model that excels at long text classification.
    LSTM gates (forget, input, output) allow selective memory retention,
    solving the vanishing gradient problem and maintaining context
    across long news articles.
    
    Parameters:
        vocab_size (int): Size of the vocabulary
        embedding_dim (int): Dimension of the embedding layer
        max_length (int): Maximum sequence length
        lstm_units (int): Number of LSTM units
    
    Returns:
        tf.keras.Model: Compiled LSTM model
    """
    model = Sequential([
        # Embedding layer with learned representations
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            name='embedding'
        ),
        
        # Spatial dropout for embedding regularization
        SpatialDropout1D(0.3, name='spatial_dropout'),
        
        # LSTM layer - the core of the model
        # Key advantages:
        # - Forget gate: selectively discards irrelevant information
        # - Input gate: decides what new information to store
        # - Output gate: controls what information to output
        # - Cell state: maintains long-term memory across the sequence
        LSTM(
            lstm_units,
            return_sequences=False,
            dropout=0.2,
            recurrent_dropout=0.2,
            name='lstm'
        ),
        
        # Dense classification layers
        Dense(128, activation='relu', name='dense_1'),
        BatchNormalization(name='batch_norm_1'),
        Dropout(0.4, name='dropout_1'),
        
        Dense(64, activation='relu', name='dense_2'),
        Dropout(0.3, name='dropout_2'),
        
        # Output layer
        Dense(1, activation='sigmoid', name='output')
    ], name='LSTM_Primary')
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_training_callbacks(model_name, models_dir='models'):
    """
    Get standard training callbacks for any model.
    
    Parameters:
        model_name (str): Name of the model (used for file naming)
        models_dir (str): Directory to save model checkpoints
    
    Returns:
        list: List of Keras callbacks
    """
    os.makedirs(models_dir, exist_ok=True)
    
    callbacks = [
        # Stop training when validation loss stops improving
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1,
            mode='min'
        ),
        
        # Save the best model based on validation accuracy
        ModelCheckpoint(
            filepath=os.path.join(models_dir, f'{model_name}_best.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        ),
        
        # Reduce learning rate when loss plateaus
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
            mode='min'
        )
    ]
    
    return callbacks


def get_model_summary_dict(model):
    """
    Extract model summary as a dictionary.
    
    Parameters:
        model (tf.keras.Model): Keras model
    
    Returns:
        dict: Model details
    """
    summary = {
        'name': model.name,
        'total_params': model.count_params(),
        'trainable_params': sum(
            tf.keras.backend.count_params(w) for w in model.trainable_weights
        ),
        'non_trainable_params': sum(
            tf.keras.backend.count_params(w) for w in model.non_trainable_weights
        ),
        'layers': []
    }
    
    for layer in model.layers:
        layer_info = {
            'name': layer.name,
            'type': layer.__class__.__name__,
            'output_shape': str(layer.output_shape) if hasattr(layer, 'output_shape') else 'N/A',
            'params': layer.count_params()
        }
        summary['layers'].append(layer_info)
    
    return summary


def print_model_comparison_table(models_dict):
    """
    Print a comparison table of multiple models.
    
    Parameters:
        models_dict (dict): Dictionary of model_name -> model pairs
    """
    print("\n" + "=" * 70)
    print("📊 MODEL ARCHITECTURE COMPARISON")
    print("=" * 70)
    print(f"{'Model':<25} {'Total Params':>15} {'Trainable':>15}")
    print("-" * 70)
    
    for name, model in models_dict.items():
        total = model.count_params()
        trainable = sum(
            tf.keras.backend.count_params(w) for w in model.trainable_weights
        )
        print(f"{name:<25} {total:>15,} {trainable:>15,}")
    
    print("=" * 70)
