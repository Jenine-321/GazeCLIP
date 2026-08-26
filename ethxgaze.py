import torch.nn as nn

from modules import resnet50

from collections import OrderedDict  # 添加这行导入
def remove_hooks(model):
    for layer in model.modules():
        layer._forward_hooks = OrderedDict()
        layer._forward_pre_hooks = OrderedDict()
        layer._backward_hooks = OrderedDict()
class gaze_network(nn.Module):
    def __init__(self, use_face=False, num_glimpses=1):
        super(gaze_network, self).__init__()
        self.gaze_network = resnet50(pretrained=True)

        self.gaze_fc = nn.Sequential(
            nn.Linear(2048, 2),
        )

    # def forward(self, x):
    #
    #
    #     #remove_hooks(self.gaze_network)
    #     self.gaze_network.cuda()
    #     feature = self.gaze_network(x)
    #     # print(feature)
    #     feature = feature.view(feature.size(0), -1)
    #     gaze = self.gaze_fc(feature)
    #
    #     return gaze
    def forward(self, x):


        #remove_hooks(self.gaze_network)
        self.gaze_network.cuda()
        feature = self.gaze_network(x)
        # print(feature)
        feature = feature.view(feature.size(0), -1)
        gaze = self.gaze_fc(feature)

        return gaze 
