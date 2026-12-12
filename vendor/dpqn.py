# Unmodified class/function bodies from mkachuee/Opportunistic notebook.
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class DPQN(nn.Module):
    def __init__(self, architecture, device):
        super(DPQN, self).__init__()
        
        # set attributes
        self.device = device
        self.n_features = architecture['n_features']
        self.n_classes = architecture['n_classes']
        self.n_hiddens = architecture['n_hiddens']
        self.share_pq = architecture['share_pq']
        self.layers_p = nn.ModuleList()
        self.layers_q = nn.ModuleList()
        
        # initialize the P-Net
        size_last = self.n_features
        for n_h in self.n_hiddens+[self.n_classes]:
            self.layers_p.append(nn.Linear(size_last, n_h))
            size_last = n_h
        
        # initialize the Q-Net
        size_last = self.n_features
        if self.share_pq:
            #self.n_hiddens_q = [n_h//4 for n_h in self.n_hiddens]
            self.n_hiddens_q = []
            for ind in range(len(self.n_hiddens)):
                if ind == 0:
                    self.n_hiddens_q.append(self.n_hiddens[ind])
                else:
                    n_h = (self.n_hiddens[ind-1]*self.n_hiddens[ind]) \
                            // (self.n_hiddens[ind-1]+self.n_hiddens_q[-1])
                    self.n_hiddens_q.append(n_h)
            for (n_h,n_h_q) in zip(self.n_hiddens, self.n_hiddens_q):
                self.layers_q.append(nn.Linear(size_last, n_h_q))
                size_last = n_h + n_h_q
            self.layers_q.append(nn.Linear(size_last, self.n_features+1))
        else:
            self.n_hiddens_q = self.n_hiddens
            for n_h in self.n_hiddens_q+[self.n_features+1]:
                self.layers_q.append(nn.Linear(size_last, n_h))
                size_last = n_h  
        
        
    def forward(self, x, mode='P', costs=None):
        """
            P: if we only need to make prediction
        """
        output_dict = {}
        if type(x) == np.ndarray:
            x = torch.from_numpy(x).to(
                device=self.device, dtype=torch.float32, non_blocking=True)
        elif type(x) == list:
            x = torch.from_numpy(np.array(x)).to(
                device=self.device, dtype=torch.float32, non_blocking=True)
        else:
            x = x.to(device=self.device, dtype=torch.float32, non_blocking=True)
        
        nan_mask = torch.isnan(x)
        #x[nan_mask] = 0.0
        #if mode == 'Q':
        #    pdb.set_trace()
        #x *= (~nan_mask).type(torch.float32)
        x.masked_fill_(nan_mask, 0.0)
        
        # P-Net forward path
        if mode in ['P', 'PQ'] or self.share_pq:
            act_last = x
            acts_p = []
            # hidden layers with dropout
            for f_layer in self.layers_p[:-1]:
                act_last = F.dropout(F.relu(f_layer(act_last)), training=True)
                acts_p.append(act_last)
            # output layer
            op = self.layers_p[-1](act_last)
            op_prob = F.softmax(op, dim=1)
            pred_prob, pred_p = torch.max(op_prob, dim=1)
            output_dict['op'] = op
            output_dict['op_prob'] = op_prob
            output_dict['pred_prob'] = pred_prob
            output_dict['pred_p'] = pred_p
        
        
        # Q-Net forward path
        if mode in ['Q', 'PQ']:
            act_last = x
            # hidden layers with dropout
            act_last = F.relu(self.layers_q[0](act_last))
            if self.share_pq:
                for (f_layer,p_act) in zip(self.layers_q[1:-1], acts_p[:-1]):
                    p_act = p_act.detach()
                    act_last = F.relu(f_layer(torch.cat([act_last, p_act], dim=1)))
                # output layer
                p_act = acts_p[-1].detach()
                oq = self.layers_q[-1](torch.cat([act_last, p_act], dim=1))
            else:
                for f_layer in self.layers_q[1:-1]:
                    act_last = F.relu(f_layer(act_last))
                # output layer
                oq = self.layers_q[-1](act_last)
            #oq = F.pad(oq, (0,1), mode='constant', value=np.nan)
            # filter output layer
            oq_a_vaild = oq.clone()
            #actn_mask = F.pad(nan_mask, (0,1), mode='constant', value=1.0)
            actn_mask = nan_mask.new_empty(*oq_a_vaild.shape)
            actn_mask[:,:-1] = nan_mask
            actn_mask[:,-1] = 1.0
            #oq_a_vaild[~actn_mask] = -1.0e30
            oq_a_vaild.masked_fill_(~actn_mask, -1.0e30)
            oq_a_vaild[:,-1] = -1.0e20
            # consider cost weightings
            if type(costs) != type(None):
                if type(costs) == np.ndarray:
                    costs = torch.from_numpy(costs).to(
                        device=self.device, dtype=torch.float32, non_blocking=True)
                oq_a_vaild[:,:-1] /= costs
            _, pred_q = torch.max(oq_a_vaild, dim=1)
            output_dict['oq'] = oq
            output_dict['pred_q'] = pred_q
            
        return output_dict
    

    def update(self, model_x, update_rate=1.0):
        """
        update weights from another model.
        update rate: controls how smooth is the update.
        """ 
        for target_param, param in zip(self.parameters(), model_x.parameters()):
            target_param.data.copy_(
                target_param.data * (1.0 - update_rate) + param.data * update_rate)
        
    def confidence(self, x, mcdrop_samples=1):
        """
        calculate the confidence historgram for each class given a sample.
        x: input sample
        mcdrop_samples: mc dropout samples to use
        """
        if type(x) == np.ndarray:
            x = torch.from_numpy(x).to(device=self.device, dtype=torch.float32, non_blocking=True)
        else:
            x = x.to(device=self.device, dtype=torch.float32, non_blocking=True)
        x_rep = x.expand(mcdrop_samples,-1)
        y_probs = self.forward(x_rep, mode='P')['op_prob']
        return y_probs.mean(dim=0)
    
    def predict(self, x, mcdrop_samples=1):
        """
        make class prediction for a sample.
        x: input sample
        mcdrop_samples: mc dropout samples to use
        """
        conf = self.confidence(x, mcdrop_samples)
        pred = torch.argmax(conf)
        return pred

def calc_reward(conf_a, conf_b, method):
    if method == 'softmax':
        reward = torch.abs(conf_a.max() - conf_b.max())
    elif method == 'Bayesian-L1':
        reward = torch.abs(conf_a - conf_b).sum()
    elif method == 'Bayesian-L2':
        reward = ((conf_a - conf_b) ** 2.0).sum()
    else:
        raise NotImplementedError('Method is not supported:', method)
    return reward.item()
