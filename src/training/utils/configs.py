dataset_root_paths = {
    "DogsVsWolves": "<your-path>/Mycroft-Data-Sharing/datasets/",
    "Spawrious": "<your-path>/Mycroft-Data-Sharing/datasets/",
    "Food101": "<your-path>/Mycroft-Data-Sharing/datasets/"
}
dataset_configs = {
    "DogsVsWolves": {"train" : {"MT_3" : "df_train_MT_3_Imagenet_8_Non-Dog-wolf-animals.pkl",
                                "DO_1" : "df_train_DO_1_Imagenet_48_no-wolf-dog-animals.pkl",
                                "DO_2" : "df_train_DO_2_Imagenet_48_no-wolf-dog-animals.pkl",
                                "DO_3" : "df_train_DO_3_Imagenet_48_no-wolf-dog-animals.pkl", 
                                "DO_4" : "df_train_DO_4_Imagenet_48_no-wolf-dog-animals.pkl",
                                "DO_5" : "df_train_DO_5_Imagenet_48_no-wolf-dog-animals.pkl",
                                "DO_6" : "df_train_DO_6_Imagenet_48_including-wolf-dog-animals_natural.pkl"
                                },
                     "val" :   {"MT_3" : "df_val_MT_3_Imagenet_8_Non-Dog-wolf-animals.pkl",
                                "DO_1" : "df_val_DO_1_Imagenet_48_no-wolf-dog-animals.pkl",
                                "DO_2" : "df_val_DO_1_Imagenet_48_no-wolf-dog-animals.pkl",
                                "DO_3" : "df_val_DO_1_Imagenet_48_no-wolf-dog-animals.pkl",
                                "DO_4" : "df_val_DO_1_Imagenet_48_no-wolf-dog-animals.pkl",
                                "DO_5" : "df_val_DO_1_Imagenet_48_no-wolf-dog-animals.pkl",
                                "DO_6" : "df_val_DO_1_Imagenet_48_no-wolf-dog-animals.pkl" }},

        "Spawrious": {
                        "train": {"MT_spawrious": "MT_spawrious_train.pkl",
                                "DO_spawrious_Easy": "DO_spawrious_Easy_train.pkl",
                                "DO_spawrious_Medium": "DO_spawrious_Medium_train.pkl",
                                "DO_spawrious_Good": "DO_spawrious_Good_train.pkl",
                                "DO_spawrious_Bad": "DO_spawrious_Bad_train.pkl",},
                        "val": {"MT_spawrious": "MT_spawrious_val.pkl",
                                "DO_spawrious_Easy": "DO_spawrious_Easy_val.pkl",
                                "DO_spawrious_Medium": "DO_spawrious_Medium_val.pkl",
                                "DO_spawrious_Good": "DO_spawrious_Good_val.pkl",
                                "DO_spawrious_Bad": "DO_spawrious_Bad_val.pkl",}
                },
        "Food101": {
                        "train": {"MT_food101": "MT_food101_train.pkl",
                                  "DO_food101": "DO_food101_train.pkl",
                                  "MT_food101_60": "MT_food101_train_60.pkl"},
                        "val":   {"MT_food101": "MT_food101_val.pkl",
                                  "DO_food101": "DO_food101_val.pkl",
                                  "MT_food101_60": "MT_food101_val.pkl"}
                }

    }
