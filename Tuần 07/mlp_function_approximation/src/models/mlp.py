import torch
import torch.nn as nn

class MLP(nn.Module):
    """
    Mô hình Multi-Layer Perceptron (MLP) cho bài toán xấp xỉ hàm số (Regression).
    Cấu trúc mạng có thể tùy chỉnh động số lượng tầng ẩn, số neuron mỗi tầng và hàm kích hoạt.
    """
    def __init__(self, input_dim=2, hidden_dims=[10, 10], output_dim=1, activation='relu'):
        """
        Khởi tạo MLP.
        
        Args:
            input_dim (int): Số lượng đặc trưng đầu vào (mặc định là 2: x1, x2).
            hidden_dims (list of int): Danh sách số lượng neuron cho mỗi tầng ẩn. 
                                       Số phần tử trong list tương ứng với số tầng ẩn (depth), 
                                       giá trị của phần tử tương ứng với số neuron (width).
            output_dim (int): Số lượng đặc trưng đầu ra (mặc định là 1: y).
            activation (str): Tên hàm kích hoạt sử dụng ở các tầng ẩn ('relu', 'tanh', 'sigmoid').
        """
        super(MLP, self).__init__()
        
        
        activation_dict = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid()
        }
        
        if activation.lower() not in activation_dict:
            raise ValueError(f"Hàm kích hoạt '{activation}' không được hỗ trợ. Hãy chọn 'relu', 'tanh', hoặc 'sigmoid'.")
            
        self.activation_fn = activation_dict[activation.lower()]
        
       
        layers = []
        current_dim = input_dim
        
    
        for h_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, h_dim))
            layers.append(self.activation_fn)
            current_dim = h_dim
            
    
        layers.append(nn.Linear(current_dim, output_dim))
        
    
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """
        Bước lan truyền xuôi (Forward pass).
        
        Args:
            x (torch.Tensor): Tensor đầu vào có kích thước (batch_size, input_dim).
            
        Returns:
            torch.Tensor: Tensor đầu ra có kích thước (batch_size, output_dim).
        """
        return self.network(x)


if __name__ == '__main__':
    
    batch_size = 32
    N = batch_size
    x_dummy = torch.randn(N, 2) 
    
    model = MLP(input_dim=2, hidden_dims=[16, 32, 16], output_dim=1, activation='tanh')
    
    y_pred = model(x_dummy)
    

    print("=== KIỂM TRA NHANH MÔ HÌNH ===")
    print(f"Cấu trúc mạng: \n{model}\n")
    print(f"Input shape (N, 2):  {x_dummy.shape}")
    print(f"Output shape (N, 1): {y_pred.shape}")
    
    assert y_pred.shape == (N, 1), "Lỗi: Kích thước đầu ra không đúng (N, 1)!"
    print("=> PASS: Mô hình nhận đúng input (N,2) và sinh đúng output (N,1).")