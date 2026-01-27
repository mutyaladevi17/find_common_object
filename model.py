import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
 
from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()

from .receptive_field import compute_proto_layer_rf_info_v2
from .cnn_features import CustomCNNFeatures

class PPNet(nn.Module):
    """
    Prototypical Part Network (PPNet) implementation.
    This model consists of a backbone CNN (features), add-on layers (1x1 convolutions),
    a prototype layer, and a fully connected last layer.
    """

    def __init__(self, features, img_size, prototype_shape, proto_layer_rf_info,
                 num_classes, incorrect_strength = 0, init_weights=True, prototype_activation_function='log',
                 add_on_layers_type='bottleneck'):
        super(PPNet, self).__init__()

        self.img_size = img_size
        self.prototype_shape = prototype_shape
        self.num_prototypes = prototype_shape[0]
        self.num_classes = num_classes
        self.epsilon = 1e-4
        self.prototype_activation_function = prototype_activation_function
        self.incorrect_strength = incorrect_strength

        # Initialize the identity matrix for prototype classes.
        # In this specific configuration, all prototypes are assigned to Class 0.
        self.prototype_class_identity = torch.zeros(self.num_prototypes, self.num_classes)
        self.prototype_class_identity[:, 0] = 1

        self.proto_layer_rf_info = proto_layer_rf_info
        self.features = features

        # Configure add-on layers which adjust the channel depth of the feature map
        # to match the channel depth of the prototypes.
        first_add_on_layer_in_channels = prototype_shape[1]

        if add_on_layers_type == 'bottleneck':
            add_on_layers = []
            current_in_channels = first_add_on_layer_in_channels
            # Create a sequence of layers reducing channels until matching prototype depth
            while (current_in_channels > self.prototype_shape[1]) or (len(add_on_layers) == 0):
                current_out_channels = max(self.prototype_shape[1], (current_in_channels // 2))
                add_on_layers.append(nn.Conv2d(current_in_channels, current_out_channels, kernel_size=1))
                add_on_layers.append(nn.ReLU())
                add_on_layers.append(nn.Conv2d(current_out_channels, current_out_channels, kernel_size=1))
                if current_out_channels > self.prototype_shape[1]:
                    add_on_layers.append(nn.ReLU())
                else:
                    add_on_layers.append(nn.Sigmoid())
                current_in_channels = current_in_channels // 2
            self.add_on_layers = nn.Sequential(*add_on_layers)
        else:
            # Simple 1x1 convolution followed by Sigmoid activation
            self.add_on_layers = nn.Sequential(
                nn.Conv2d(self.prototype_shape[1], self.prototype_shape[1], kernel_size=1),
                nn.Sigmoid()
            )

        # Learnable prototype vectors
        self.prototype_vectors = nn.Parameter(torch.rand(self.prototype_shape), requires_grad=True)
        # Fixed tensor of ones used for distance calculation
        self.ones = nn.Parameter(torch.ones(self.prototype_shape), requires_grad=False)
        # Final linear layer mapping prototype similarities to class logits
        self.last_layer = nn.Linear(self.num_prototypes, self.num_classes, bias=True)

        if init_weights:
            self._initialize_weights()

    def conv_features(self, x):
        """
        Extracts features from the input image using the backbone CNN and add-on layers.
        """
        x = self.features(x)
        x = self.add_on_layers(x)
        return x

    def _l2_convolution(self, x):
        """
        Calculates the squared Euclidean distance between the input feature patches and the prototype vectors.
        This is implemented using convolution operations for efficiency:
        ||x - p||^2 = ||x||^2 + ||p||^2 - 2 * <x, p>
        """
        # Calculate ||x||^2 for each patch
        x2 = x ** 2
        x2_patch_sum = F.conv2d(input=x2, weight=self.ones)

        # Calculate ||p||^2 for each prototype
        p2 = self.prototype_vectors ** 2
        p2 = torch.sum(p2, dim=(1, 2, 3))
        p2_reshape = p2.view(-1, 1, 1)

        # Calculate <x, p> (convolution)
        xp = F.conv2d(input=x, weight=self.prototype_vectors)

        # Combine terms to get squared distance
        intermediate_result = - 2 * xp + p2_reshape
        distances = F.relu(x2_patch_sum + intermediate_result)

        return distances

    def prototype_distances(self, x):
        """
        Computes the distance map between the input image patches and the prototypes.
        """
        conv_features = self.conv_features(x)
        distances = self._l2_convolution(conv_features)
        return distances

    def distance_2_similarity(self, distances):
        """
        Transforms distances into similarity scores using the specified activation function.
        """
        if self.prototype_activation_function == 'log':
            return torch.log((distances + 1) / (distances + self.epsilon))
        elif self.prototype_activation_function == 'linear':
            return -distances
        else:
            return self.prototype_activation_function(distances)


    def forward(self, x):
        """
        Performs the forward pass of the network.
        Returns class logits, minimum distances to prototypes, and the convolutional feature maps.
        """
        # Compute features for return
        conv_features = self.features(x)
        conv_features = self.add_on_layers(conv_features)

        # Compute distances (re-computes features internally)
        distances = self.prototype_distances(x)

        # Global min pooling to find the best matching patch for each prototype
        min_distances = -F.max_pool2d(-distances, kernel_size=(distances.size()[2], distances.size()[3]))
        min_distances = min_distances.view(-1, self.num_prototypes)

        # Convert distances to similarity scores
        prototype_activations = self.distance_2_similarity(min_distances)

        # Compute final logits
        logits = self.last_layer(prototype_activations)
        return logits, min_distances, conv_features

    def push_forward(self, x):
        """
        Forward pass specifically for the prototype projection (push) phase.
        Returns the feature maps and the distance maps.
        """
        conv_output = self.conv_features(x)
        distances = self._l2_convolution(conv_output)
        return conv_output, distances

    def set_last_layer_incorrect_connection(self):
        """
        Manually initializes the weights of the last linear layer.
        Sets positive weights for Class 0 (Defects) and negative weights for Class 1.
        """
        with torch.no_grad():
            # Set weights for Class 0 to 1.0
            self.last_layer.weight.data[0, :] = 1.0

            # Set weights for Class 1 to -0.5
            self.last_layer.weight.data[1, :] = -0.5

            # Set biases
            if self.last_layer.bias is not None:
                self.last_layer.bias.data[0] = -0.5
                self.last_layer.bias.data[1] = 0.5

    def _initialize_weights(self):
        """
        Initializes weights for the add-on layers and the last layer.
        """
        for m in self.add_on_layers.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.set_last_layer_incorrect_connection()

def construct_PPNet(PPNetConfig):
    """
    Factory function to construct a PPNet instance based on the provided configuration.
    Calculates receptive field information before initializing the network.
    """
    features = CustomCNNFeatures(PPNetConfig)
    layer_filter_sizes, layer_strides, layer_paddings = features.conv_info()

    proto_layer_rf_info = compute_proto_layer_rf_info_v2(
        img_size=PPNetConfig.img_size,
        layer_filter_sizes=layer_filter_sizes,
        layer_strides=layer_strides,
        layer_paddings=layer_paddings,
        prototype_kernel_size=PPNetConfig.prototype_shape[2]
    )

    return PPNet(
        features=features,
        img_size=PPNetConfig.img_size,
        prototype_shape=PPNetConfig.prototype_shape,
        proto_layer_rf_info=proto_layer_rf_info,
        num_classes=PPNetConfig.num_classes,
        incorrect_strength=PPNetConfig.incorrect_strength,
        init_weights=True,
        prototype_activation_function=PPNetConfig.prototype_activation_function,
        add_on_layers_type=PPNetConfig.add_on_layers_type
    )
