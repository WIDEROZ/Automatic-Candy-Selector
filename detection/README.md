# Detection
### 1 - Train the model
#### Step 1
Activate your virtual environment

#### Step 2
Execute the script :
```bash
python3 train.py
```

#### Step 3
Look at the terminal and go in the following folder : 
```
Logging results to .../runs/detect/...
```
after doing that you can go in the `weights` folder and copy the `best.pt` file in the `detection` directory of the project. 

### 2 - Test the model
#### Step 1
Activate your virtual environment

#### Step 2
Put some test images in the `image` folder

#### Step 3



Execute the script :
```bash
python3 inference.py
```
