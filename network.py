from __future__ import absolute_import
from __future__ import print_function
from __future__ import division
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.hub as hub
from torchvision import models as tv_models
from torchvision.models import vgg19
from torchvision.models.feature_extraction import create_feature_extractor, get_graph_node_names


def _replace_classifier(model, num_classes):
    """Replace a common classification head while retaining its input width."""
    for path in ('fc', 'classifier', 'head', 'heads.head', 'head.fc'):
        parent = model
        path_parts = path.split('.')
        try:
            for part in path_parts[:-1]:
                parent = getattr(parent, part)
            name = path_parts[-1]
            head = getattr(parent, name)
        except AttributeError:
            continue

        if isinstance(head, nn.Linear):
            if head.out_features != num_classes:
                setattr(
                    parent, name,
                    nn.Linear(head.in_features, num_classes, bias=head.bias is not None)
                )
            return

        if isinstance(head, (nn.Sequential, nn.ModuleList)):
            for index in range(len(head) - 1, -1, -1):
                layer = head[index]
                if isinstance(layer, nn.Linear):
                    if layer.out_features != num_classes:
                        head[index] = nn.Linear(
                            layer.in_features, num_classes, bias=layer.bias is not None
                        )
                    return

    raise ValueError(
        'Could not find a supported linear classification head on the loaded model. '
        'Use a model with an fc, classifier, head, heads.head, or head.fc layer.'
    )

def replace_classifier_head(net, num_class):
    """Dynamically replaces the final classification layer across torchvision architectures."""
    if hasattr(net, 'fc') and isinstance(net.fc, nn.Linear):
        net.fc = nn.Linear(net.fc.in_features, num_class)
    elif hasattr(net, 'classifier'):
        if isinstance(net.classifier, nn.Linear):
            net.classifier = nn.Linear(net.classifier.in_features, num_class)
        elif isinstance(net.classifier, nn.Sequential):
            for idx in range(len(net.classifier) - 1, -1, -1):
                if isinstance(net.classifier[idx], nn.Linear):
                    in_f = net.classifier[idx].in_features
                    net.classifier[idx] = nn.Linear(in_f, num_class)
                    break
                elif isinstance(net.classifier[idx], nn.Conv2d):
                    # Handles SqueezeNet-style Conv2d classifiers
                    conv = net.classifier[idx]
                    net.classifier[idx] = nn.Conv2d(
                        conv.in_channels, num_class,
                        kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding
                    )
                    break
    elif hasattr(net, 'head') and isinstance(net.head, nn.Linear):
        net.head = nn.Linear(net.head.in_features, num_class)
    elif hasattr(net, 'heads') and hasattr(net.heads, 'head') and isinstance(net.heads.head, nn.Linear):
        net.heads.head = nn.Linear(net.heads.head.in_features, num_class)
    else:
        raise ValueError(f"Unsupported classifier structure for model: {type(net).__name__}")

def _primary_tensor(value):
    """Return the logits/features tensor from common model output containers."""
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, dict):
        for key in ('logits', 'out'):
            if key in value:
                return _primary_tensor(value[key])
        for item in value.values():
            try:
                return _primary_tensor(item)
            except TypeError:
                continue
    elif isinstance(value, (tuple, list)):
        for item in value:
            try:
                return _primary_tensor(item)
            except TypeError:
                continue
    raise TypeError('Expected a tensor in the model output.')


def define_tsnet(name, num_class, cuda=True, hub_repo=None, hub_source='github', return_nodes=None,
                 input_size=32):
    if hub_repo is not None:
        if hub_repo == 'torchvision':
            print(f"Loading {name} from local torchvision.models (weights='DEFAULT')")
            net = tv_models.get_model(name, weights='DEFAULT')
        else:
            print(f"Loading {name} from {hub_source} hub: {hub_repo}")
            net = torch.hub.load(hub_repo, name, source=hub_source, pretrained=True)

        # Dynamically adapt the final classification layer for target num_class
        replace_classifier_head(net, num_class)

        # AUTO-DISCOVERY: If no manual mapping is provided, figure it out dynamically
        if return_nodes is None:
            print("Auto-discovering distillation nodes...")
            return_nodes = auto_discover_nodes(
                net, input_shape=(2, 3, input_size, input_size)
            )
            print(f"Discovered mapping: {return_nodes}")

        # Wrap the model to expose intermediate feature stages and logits.
        net = HubModelWrapper(net, return_nodes)
    else:
        # Fallback to local offline custom architectures
        if name == 'vgg19':
            net = VGG_Supernet(num_classes=num_class)
        elif name == 'vgg19_slim':
            net = VGG_Slim(num_classes=num_class)
        elif name in ['vgg19_pretrained', 'vgg19_teacher']:
            net = PretrainedVGG19(num_classes=num_class)
        elif name == 'resnet20':
            net = resnet20(num_class=num_class)
        elif name == 'resnet110':
            net = resnet110(num_class=num_class)
        else:
            raise Exception('Model name does not exist.')

    if cuda:
        net = torch.nn.DataParallel(net).cuda()
    else:
        net = torch.nn.DataParallel(net)

    return net

def auto_discover_nodes(model, input_shape=(2, 3, 32, 32)):
    """
    Passes a dummy tensor through the model to track feature map shapes
    and automatically maps the stage boundaries for distillation.
    """
    was_training = model.training
    model.eval()

    train_nodes, _ = get_graph_node_names(model)

    # Create an extractor that returns the output of every single node
    extractor = create_feature_extractor(model, return_nodes={n: n for n in train_nodes})

    # Ensure the extractor is on CPU for the dummy pass to avoid CUDA memory bloat
    extractor = extractor.cpu()
    dummy_input = torch.randn(input_shape)

    with torch.no_grad():
        features = extractor(dummy_input)

    stage_boundaries = []
    current_h = input_shape[2]
    last_4d_node = None
    feat_node = None

    # Iterate through the execution graph in order
    for node_name, feat in features.items():
        if isinstance(feat, torch.Tensor):
            # Track spatial resolution drops (Pooling / Strided Convs)
            if feat.dim() == 4:
                h = feat.shape[2]
                if h < current_h:
                    # The resolution dropped, so the PREVIOUS node was the end of the stage
                    if last_4d_node is not None and last_4d_node not in stage_boundaries:
                        stage_boundaries.append(last_4d_node)
                    current_h = h
                last_4d_node = node_name

            # Track the flattened feature vector
            elif feat.dim() == 2:
                # Continuously update until the end to capture the final layer before 'out'
                if node_name != train_nodes[-1]:
                    feat_node = node_name

    # Always include the final 4D convolutional stage (handles models using mean([2, 3]) instead of pooling)
    if last_4d_node is not None and last_4d_node not in stage_boundaries:
        stage_boundaries.append(last_4d_node)

    # Fallback: if no 2D flattening node is found, use the final 4D node
    if feat_node is None:
        feat_node = last_4d_node

    distillation_nodes = {
        node: f'stage_{index}'
        for index, node in enumerate(stage_boundaries)
        if node is not None
    }
    if feat_node is not None and feat_node not in distillation_nodes:
        distillation_nodes[feat_node] = 'feat'
    distillation_nodes[train_nodes[-1]] = 'out'

    model.train(was_training)

    return distillation_nodes

class HubModelWrapper(nn.Module):
    def __init__(self, base_model, return_nodes, stage_channels=None):
        super().__init__()
        was_training = base_model.training
        base_model.eval()
        try:
            self.feature_extractor = create_feature_extractor(
                base_model, return_nodes=return_nodes
            )
        finally:
            base_model.train(was_training)
        
        # Build 1x1 projection layers to unify channel depths and prevent slicing data loss
        self.projectors = nn.ModuleList()
        if stage_channels:
            min_c = min(stage_channels)
            for c in stage_channels:
                self.projectors.append(nn.Conv2d(c, min_c, kernel_size=1, bias=False))

    def forward(self, x):
        features_dict = self.feature_extractor(x)
        
        intermediate_features = []
        feat = None
        out = None
        
        idx = 0
        for alias, tensor in features_dict.items():
            if alias == 'out':
                out = _primary_tensor(tensor)
            elif alias == 'feat':
                feat = _primary_tensor(tensor)
            else:
                tensor = _primary_tensor(tensor)
                # Route the stage through its assigned 1x1 projection layer
                if hasattr(self, 'projectors') and len(self.projectors) > idx:
                    tensor = self.projectors[idx](tensor)
                intermediate_features.append(tensor)
                idx += 1
                
        return intermediate_features, feat, out

class VGG19_KD(nn.Module):
    def __init__(self, num_classes=100):
        super(VGG19_KD, self).__init__()
        # Load the base VGG19 architecture without pretrained ImageNet weights
        base_vgg = vgg19(pretrained=False)
        self.features = base_vgg.features
        
        # Rebuild classifier for CIFAR 32x32 -> 1x1x512 spatial reduction
        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        # Manually chunk the sequential features into blocks matching ResNet's stages
        # pool1=idx 4, pool2=idx 9, pool3=idx 18, pool4=idx 27, pool5=idx 36
        stem = self.features[:10](x)
        rb1 = self.features[10:19](stem)
        rb2 = self.features[19:28](rb1)
        rb3 = self.features[28:37](rb2)

        feat = rb3.view(rb3.size(0), -1)
        out = self.classifier(feat)

        # Pack ONLY the active feature maps into the dynamic list
        intermediate_features = [stem, rb1, rb2, rb3]

        return intermediate_features, feat, out

    def get_channel_num(self):
		# Match expected channel return signatures if using VID/AFD loss modes
        return [64, 128, 256, 512, 512]


class PretrainedVGG19(VGG19_KD):
	"""VGG19 with ImageNet convolution weights and a CIFAR classifier head."""

	def __init__(self, num_classes=100):
		super(PretrainedVGG19, self).__init__(num_classes=num_classes)
		self._load_imagenet_features()

	def _load_imagenet_features(self):
		try:
			base_vgg = vgg19(weights='DEFAULT')
		except (TypeError, ValueError):
			base_vgg = vgg19(pretrained=True)
		self.features.load_state_dict(base_vgg.features.state_dict())


class DynamicConv2d(nn.Conv2d):
    def __init__(self, max_in_channels, max_out_channels, kernel_size, stride=1, padding=0, bias=True):
        super(DynamicConv2d, self).__init__(
            max_in_channels, max_out_channels, kernel_size, 
            stride=stride, padding=padding, bias=bias
        )
        # The layer tracks the maximum possible size, but can use smaller slices.

    def forward(self, x, active_out_channels):
        # x.size(1) tells us how many channels the previous layer actually output
        active_in_channels = x.size(1)
        
        # Slice the weight tensor: [active_out, active_in, kernel_h, kernel_w]
        weight_slice = self.weight[:active_out_channels, :active_in_channels, :, :]
        
        # Slice the bias tensor if it exists
        bias_slice = self.bias[:active_out_channels] if self.bias is not None else None

        # Perform the convolution with the dynamically sliced weights
        return F.conv2d(x, weight_slice, bias_slice, self.stride, self.padding, self.dilation, self.groups)


class VGG_Supernet(nn.Module):
    def __init__(self, num_classes=100):
        super(VGG_Supernet, self).__init__()

		# VGG19 convolution widths: 64x2, 128x2, 256x4, 512x8.
        self.max_config = [64, 64, 128, 128, 256, 256, 256, 256,
                           512, 512, 512, 512, 512, 512, 512, 512]
        
        # Block 1 (Stem Part 1)
        self.conv1 = DynamicConv2d(3, 64, 3, padding=1)
        self.conv2 = DynamicConv2d(64, 64, 3, padding=1)
        
        # Block 2 (Stem Part 2)
        self.conv3 = DynamicConv2d(64, 128, 3, padding=1)
        self.conv4 = DynamicConv2d(128, 128, 3, padding=1)
        
        # Block 3 (RB1)
        self.conv5 = DynamicConv2d(128, 256, 3, padding=1)
        self.conv6 = DynamicConv2d(256, 256, 3, padding=1)
        self.conv7 = DynamicConv2d(256, 256, 3, padding=1)
        self.conv8 = DynamicConv2d(256, 256, 3, padding=1)
        
        # Block 4 (RB2)
        self.conv9 = DynamicConv2d(256, 512, 3, padding=1)
        self.conv10 = DynamicConv2d(512, 512, 3, padding=1)
        self.conv11 = DynamicConv2d(512, 512, 3, padding=1)
        self.conv12 = DynamicConv2d(512, 512, 3, padding=1)
        
        # Block 5 (RB3)
        self.conv13 = DynamicConv2d(512, 512, 3, padding=1)
        self.conv14 = DynamicConv2d(512, 512, 3, padding=1)
        self.conv15 = DynamicConv2d(512, 512, 3, padding=1)
        self.conv16 = DynamicConv2d(512, 512, 3, padding=1)
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # CIFAR 32x32 pooled 5 times becomes 1x1. Max features = 512
        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x, channel_config=None):
        # Default to full VGG19 if no config is provided (used for base training)
        if channel_config is None:
            channel_config = self.max_config
            
        # Block 1
        x = F.relu(self.conv1(x, channel_config[0]))
        x = F.relu(self.conv2(x, channel_config[1]))
        x = self.pool(x)
        
        # Block 2
        x = F.relu(self.conv3(x, channel_config[2]))
        x = F.relu(self.conv4(x, channel_config[3]))
        stem = self.pool(x)
        
        # Block 3 (RB1)
        x = F.relu(self.conv5(stem, channel_config[4]))
        x = F.relu(self.conv6(x, channel_config[5]))
        x = F.relu(self.conv7(x, channel_config[6]))
        x = F.relu(self.conv8(x, channel_config[7]))
        rb1 = self.pool(x)
        
        # Block 4 (RB2)
        x = F.relu(self.conv9(rb1, channel_config[8]))
        x = F.relu(self.conv10(x, channel_config[9]))
        x = F.relu(self.conv11(x, channel_config[10]))
        x = F.relu(self.conv12(x, channel_config[11]))
        rb2 = self.pool(x)
        
        # Block 5 (RB3)
        x = F.relu(self.conv13(rb2, channel_config[12]))
        x = F.relu(self.conv14(x, channel_config[13]))
        x = F.relu(self.conv15(x, channel_config[14]))
        x = F.relu(self.conv16(x, channel_config[15]))
        rb3 = self.pool(x)
        
        feat = rb3.view(rb3.size(0), -1)
        
        # Dynamically slice the first linear layer to match active channels from conv16
        active_features = feat.size(1)
        weight_slice = self.classifier[0].weight[:, :active_features]
        bias_slice = self.classifier[0].bias
        out = F.linear(feat, weight_slice, bias_slice)
        
        # Pass through remainder of classifier
        out = self.classifier[1:](out)

        # Return tuples to satisfy train_kd.py structure
        return (stem, stem), (rb1, rb1), (rb2, rb2), (rb3, rb3), feat, out

    def get_channel_num(self):
        return [64, 128, 256, 512, 512]


def initialize_vgg19_supernet(supernet):
	"""Copy ImageNet VGG19 convolution weights into a NAS supernet."""
	try:
		base_vgg = vgg19(weights='DEFAULT')
	except (TypeError, ValueError):
		base_vgg = vgg19(pretrained=True)

	target = supernet.module if isinstance(supernet, nn.DataParallel) else supernet
	target_layers = [target.conv1, target.conv2, target.conv3, target.conv4,
					 target.conv5, target.conv6, target.conv7, target.conv8,
					 target.conv9, target.conv10, target.conv11, target.conv12,
					 target.conv13, target.conv14, target.conv15, target.conv16]
	source_layers = [layer for layer in base_vgg.features if isinstance(layer, nn.Conv2d)]

	with torch.no_grad():
		for target_layer, source_layer in zip(target_layers, source_layers):
			target_layer.weight.copy_(source_layer.weight)
			target_layer.bias.copy_(source_layer.bias)

	return supernet


class VGG_Slim(VGG_Supernet):
    def __init__(self, num_classes=100):
        super(VGG_Slim, self).__init__(num_classes)
        # Paste the exact array generated by search.py here
        self.discovered_config = [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64]

    def forward(self, x, channel_config=None):
        # Ignore any passed config and strictly route the tensor through the discovered shape
        return super().forward(x, channel_config=self.discovered_config)

class resblock(nn.Module):
	def __init__(self, in_channels, out_channels, return_before_act):
		super(resblock, self).__init__()
		self.return_before_act = return_before_act
		self.downsample = (in_channels != out_channels)
		if self.downsample:
			self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
			self.ds    = nn.Sequential(*[
							nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),
							nn.BatchNorm2d(out_channels)
							])
		else:
			self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
			self.ds    = None
		self.bn1   = nn.BatchNorm2d(out_channels)
		self.relu  = nn.ReLU()
		self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
		self.bn2   = nn.BatchNorm2d(out_channels)

	def forward(self, x):
		residual = x

		pout = self.conv1(x) # pout: pre out before activation
		pout = self.bn1(pout)
		pout = self.relu(pout)

		pout = self.conv2(pout)
		pout = self.bn2(pout)

		if self.downsample:
			residual = self.ds(x)

		pout += residual
		out  = self.relu(pout)

		if not self.return_before_act:
			return out
		else:
			return pout, out


class resnet20(nn.Module):
	def __init__(self, num_class):
		super(resnet20, self).__init__()
		self.conv1   = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
		self.bn1     = nn.BatchNorm2d(16)
		self.relu    = nn.ReLU()

		self.res1 = self.make_layer(resblock, 3, 16, 16)
		self.res2 = self.make_layer(resblock, 3, 16, 32)
		self.res3 = self.make_layer(resblock, 3, 32, 64)

		self.avgpool = nn.AvgPool2d(8)
		self.fc      = nn.Linear(64, num_class)

		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
				if m.bias is not None:
					nn.init.constant_(m.bias, 0)
			elif isinstance(m, nn.BatchNorm2d):
				nn.init.constant_(m.weight, 1)
				nn.init.constant_(m.bias, 0)

		self.num_class = num_class

	def make_layer(self, block, num, in_channels, out_channels): # num must >=2
		layers = [block(in_channels, out_channels, False)]
		for i in range(num-2):
			layers.append(block(out_channels, out_channels, False))
		layers.append(block(out_channels, out_channels, True))
		return nn.Sequential(*layers)

	def forward(self, x):
		pstem = self.conv1(x) 
		pstem = self.bn1(pstem)
		stem  = self.relu(pstem)

		rb1 = self.res1(stem)
		rb2 = self.res2(rb1[1])
		rb3 = self.res3(rb2[1])

		intermediate_features = [stem, rb1[1], rb2[1], rb3[1]]

		feat = self.avgpool(rb3[1])
		feat = feat.view(feat.size(0), -1)
		out  = self.fc(feat)

		return intermediate_features, feat, out

	def get_channel_num(self):
		return [16, 16, 32, 64, 64, self.num_class]

	def get_chw_num(self):
		return [(16, 32, 32),
				(16, 32, 32),
				(32, 16, 16),
				(64, 8 , 8 ),
				(64,),
				(self.num_class,)]

class resnet110(nn.Module):
	def __init__(self, num_class):
		super(resnet110, self).__init__()
		self.conv1   = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
		self.bn1     = nn.BatchNorm2d(16)
		self.relu    = nn.ReLU()

		self.res1 = self.make_layer(resblock, 18, 16, 16)
		self.res2 = self.make_layer(resblock, 18, 16, 32)
		self.res3 = self.make_layer(resblock, 18, 32, 64)

		self.avgpool = nn.AvgPool2d(8)
		self.fc      = nn.Linear(64, num_class)

		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
				if m.bias is not None:
					nn.init.constant_(m.bias, 0)
			elif isinstance(m, nn.BatchNorm2d):
				nn.init.constant_(m.weight, 1)
				nn.init.constant_(m.bias, 0)

		self.num_class = num_class

	def make_layer(self, block, num, in_channels, out_channels):  # num must >=2
		layers = [block(in_channels, out_channels, False)]
		for i in range(num-2):
			layers.append(block(out_channels, out_channels, False))
		layers.append(block(out_channels, out_channels, True))
		return nn.Sequential(*layers)

	def forward(self, x):
		pstem = self.conv1(x)
		pstem = self.bn1(pstem)
		stem  = self.relu(pstem)

		rb1 = self.res1(stem)
		rb2 = self.res2(rb1[1])
		rb3 = self.res3(rb2[1])

		intermediate_features = [stem, rb1[1], rb2[1], rb3[1]]

		feat = self.avgpool(rb3[1])
		feat = feat.view(feat.size(0), -1)
		out  = self.fc(feat)

		return intermediate_features, feat, out

	def get_channel_num(self):
		return [16, 16, 32, 64, 64, self.num_class]

	def get_chw_num(self):
		return [(16, 32, 32),
				(16, 32, 32),
				(32, 16, 16),
				(64, 8 , 8 ),
				(64,),
				(self.num_class,)]


def define_paraphraser(in_channels_t, k, use_bn, cuda=True):
	net = paraphraser(in_channels_t, k, use_bn)
	if cuda:
		net = torch.nn.DataParallel(net).cuda()
	else:
		net = torch.nn.DataParallel(net)

	return net


class paraphraser(nn.Module):
	def __init__(self, in_channels_t, k, use_bn=True):
		super(paraphraser, self).__init__()
		factor_channels = int(in_channels_t*k)
		self.encoder = nn.Sequential(*[
				nn.Conv2d(in_channels_t, in_channels_t, 3, 1, 1, bias=bool(1-use_bn)),
				nn.BatchNorm2d(in_channels_t) if use_bn else nn.Sequential(),
				nn.LeakyReLU(0.1, inplace=True),
				nn.Conv2d(in_channels_t, factor_channels, 3, 1, 1, bias=bool(1-use_bn)),
				nn.BatchNorm2d(factor_channels) if use_bn else nn.Sequential(),
				nn.LeakyReLU(0.1, inplace=True),
				nn.Conv2d(factor_channels, factor_channels, 3, 1, 1, bias=bool(1-use_bn)),
				nn.BatchNorm2d(factor_channels) if use_bn else nn.Sequential(),
				nn.LeakyReLU(0.1, inplace=True),
			])
		self.decoder = nn.Sequential(*[
				nn.ConvTranspose2d(factor_channels, factor_channels, 3, 1, 1, bias=bool(1-use_bn)),
				nn.BatchNorm2d(factor_channels) if use_bn else nn.Sequential(),
				nn.LeakyReLU(0.1, inplace=True),
				nn.ConvTranspose2d(factor_channels, in_channels_t, 3, 1, 1, bias=bool(1-use_bn)),
				nn.BatchNorm2d(in_channels_t) if use_bn else nn.Sequential(),
				nn.LeakyReLU(0.1, inplace=True),
				nn.ConvTranspose2d(in_channels_t, in_channels_t, 3, 1, 1, bias=bool(1-use_bn)),
				nn.BatchNorm2d(in_channels_t) if use_bn else nn.Sequential(),
				nn.LeakyReLU(0.1, inplace=True),
			])

		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
				if m.bias is not None:
					nn.init.constant_(m.bias, 0)
			if isinstance(m, nn.BatchNorm2d):
				nn.init.constant_(m.weight, 1)
				nn.init.constant_(m.bias, 0)

	def forward(self, x):
		z   = self.encoder(x)
		out = self.decoder(z)
		return z, out


def define_translator(in_channels_s, in_channels_t, k, use_bn=True, cuda=True):
	net = translator(in_channels_s, in_channels_t, k, use_bn)
	if cuda:
		net = torch.nn.DataParallel(net).cuda()
	else:
		net = torch.nn.DataParallel(net)

	return net


class translator(nn.Module):
	def __init__(self, in_channels_s, in_channels_t, k, use_bn=True):
		super(translator, self).__init__()
		factor_channels = int(in_channels_t*k)
		self.encoder = nn.Sequential(*[
				nn.Conv2d(in_channels_s, in_channels_s, 3, 1, 1, bias=bool(1-use_bn)),
				nn.BatchNorm2d(in_channels_s) if use_bn else nn.Sequential(),
				nn.LeakyReLU(0.1, inplace=True),
				nn.Conv2d(in_channels_s, factor_channels, 3, 1, 1, bias=bool(1-use_bn)),
				nn.BatchNorm2d(factor_channels) if use_bn else nn.Sequential(),
				nn.LeakyReLU(0.1, inplace=True),
				nn.Conv2d(factor_channels, factor_channels, 3, 1, 1, bias=bool(1-use_bn)),
				nn.BatchNorm2d(factor_channels) if use_bn else nn.Sequential(),
				nn.LeakyReLU(0.1, inplace=True),
			])

		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
				if m.bias is not None:
					nn.init.constant_(m.bias, 0)
			if isinstance(m, nn.BatchNorm2d):
				nn.init.constant_(m.weight, 1)
				nn.init.constant_(m.bias, 0)

	def forward(self, x):
		z   = self.encoder(x)
		return z
