from .adaptivedataloader import AdaptiveDSSDataLoader
from cords.selectionstrategies.SL import GradMatchStrategy
import time, copy, torch

class GradMatchDataLoader(AdaptiveDSSDataLoader):
    """
    Implements the GradMatchDataLoader that serves as the dataloader for the adaptive GradMatch subset selection strategy from the paper 
    :footcite:`pmlr-v139-killamsetty21a`.

    Parameters
    -----------
    train_loader: torch.utils.data.DataLoader class
        Dataloader of the training dataset
    val_loader: torch.utils.data.DataLoader class
        Dataloader of the validation dataset
    dss_args: dict
        Data subset selection arguments dictionary required for GradMatch subset selection strategy
    logger: class
        Logger for logging the information
    """
    def __init__(self, train_loader, val_loader, dss_args, logger, *args, **kwargs):
        """
        Constructor function
        """
        # Arguments assertion check
        assert "model" in dss_args.keys(), "'model' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "loss" in dss_args.keys(), "'loss' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        if dss_args.loss.reduction != "none":
            raise ValueError("Please set 'reduction' of loss function to 'none' for adaptive subset selection strategies")
        assert "eta" in dss_args.keys(), "'eta' is a compulsory argument. Include it as a key in dss_args"
        assert "num_classes" in dss_args.keys(), "'num_classes' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "linear_layer" in dss_args.keys(), "'linear_layer' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "selection_type" in dss_args.keys(), "'selection_type' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "valid" in dss_args.keys(), "'valid' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "v1" in dss_args.keys(), "'v1' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "lam" in dss_args.keys(), "'lam' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "eps" in dss_args.keys(), "'eps' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "joint_optimization" in dss_args.keys(), "joint_optimization is a compulsory argument for GradMatch"
        assert "geometric_matrix_dict" in dss_args.keys(), "geometric_matrix_dict is a compulsory argument for GradMatch"
        assert "curr_class" in dss_args.keys(), "curr_class is a compulsory argument for GradMatch"
        assert "lam2" in dss_args.keys(), "lam2 is a compulsory argument for GradMatch"
        
        super(GradMatchDataLoader, self).__init__(train_loader, val_loader, dss_args,
                                                  logger, *args, **kwargs)
        
        # Check if the model is Vision Transformer or CNN
        #print("Model type:", type(dss_args['model']))
        print("Model",str(dss_args['model'])[:17])
        if (str(dss_args['model'])[:17] == "VisionTransformer"):
            # Initialize ViTs
            print("ViT imported successfully")
            self.train_model = dss_args['model']
            self.logger.debug('Vision Transformer model detected.')
        else:
            # Initialize CNNs
            self.train_model = dss_args['model']
            self.logger.debug('CNN model detected.')
        # Initialize GradMatch strategy for ViT or CNN
        self.strategy = GradMatchStrategy(train_loader, val_loader, copy.deepcopy(self.train_model), 
                                          dss_args.loss, dss_args.eta, dss_args.device, 
                                          dss_args.num_classes, dss_args.linear_layer, 
                                          dss_args.selection_type, logger, dss_args.curr_class,
                                          dss_args.valid, dss_args.v1, dss_args.lam, 
                                          dss_args.eps, dss_args.lam2, dss_args.joint_optimization, 
                                          dss_args.geometric_matrix_dict)
        self.logger.debug('GradMatch dataloader initialized.')

    def _resample_subset_indices(self):
        """
        Function that calls the GradMatch subset selection strategy to sample new subset indices and the corresponding subset weights.
        """
        start = time.time()
        self.logger.debug("Epoch: {0:d}, requires subset selection.".format(self.cur_epoch))
        
        # Create a deep copy of the model state dict (important for updating the model state correctly)
        cached_state_dict = copy.deepcopy(self.train_model.state_dict())
        clone_dict = copy.deepcopy(self.train_model.state_dict())
        
        # Perform subset selection using the GradMatch strategy
        subset_indices, subset_weights = self.strategy.select(self.budget, clone_dict)
        
        # Restore the original model state dict after selection
        self.train_model.load_state_dict(cached_state_dict)
        
        end = time.time()
        self.logger.info("Epoch: {0:d}, GradMatch subset selection finished, takes {1:.4f} seconds.".format(self.cur_epoch, (end - start)))
        
        return subset_indices, subset_weights
