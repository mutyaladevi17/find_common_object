import torch.nn as nn
import sys
 
from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()

class CustomCNNFeatures(nn.Module):
    """
    A custom Convolutional Neural Network (CNN) module for feature extraction.

    This class dynamically constructs a sequence of convolutional layers followed by
    batch normalization, ReLU activation, and average pooling based on the provided
    configuration object. It also tracks filter sizes, strides, and paddings for
    receptive field calculations.
    """

    def __init__(self, PPNetConfig):
        super(CustomCNNFeatures, self).__init__()

        layers = []
        in_channels = PPNetConfig.input_channels

        for i, layer_config in enumerate(PPNetConfig.cnn_layers):
            out_channels = layer_config['out_channels']
            kernel_size = layer_config['kernel_size']
            stride = layer_config['stride']
            padding = layer_config['padding']

            # Construct the convolutional block: Conv2d -> BatchNorm -> ReLU
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))

            # Apply Average Pooling after every convolutional block
            layers.append(nn.AvgPool2d(kernel_size=2, stride=2))

            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        # Store geometric parameters of layers to compute the receptive field later
        self._filter_sizes = []
        self._strides = []
        self._paddings = []

        for i, layer_config in enumerate(PPNetConfig.cnn_layers):
            # Record parameters for the Convolutional layer
            self._filter_sizes.append(layer_config['kernel_size'])
            self._strides.append(layer_config['stride'])
            self._paddings.append(layer_config['padding'])

            # Record parameters for the Average Pooling layer (fixed kernel=2, stride=2, padding=0)
            self._filter_sizes.append(2)
            self._strides.append(2)
            self._paddings.append(0)

        self._initialize_weights()

    def forward(self, x):
        """
        Propagates the input tensor through the feature extraction layers.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: The extracted feature map.
        """
        return self.features(x)

    def conv_info(self):
        """
        Retrieves the geometric information of the convolutional and pooling layers.

        Returns:
            tuple: A tuple containing three lists:
                - filter_sizes: Kernel sizes for each layer.
                - strides: Stride values for each layer.
                - paddings: Padding values for each layer.
        """
        return self._filter_sizes, self._strides, self._paddings

    def _initialize_weights(self):
        """
        Initializes the weights of the network layers.

        Applies Kaiming Normal initialization to Convolutional layers and
        constant initialization to Batch Normalization layers.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
