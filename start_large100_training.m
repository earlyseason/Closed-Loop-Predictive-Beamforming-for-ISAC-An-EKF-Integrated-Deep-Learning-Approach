%START_LARGE100_TRAINING 准备 large100 数据、训练模型并画 K=5 的训练 loss。
addpath(fileparts(mfilename('fullpath')));

dataSummary = prepare_training_data('large100');
disp(dataSummary);

trainLog = train_reproduction('large100');
plot_training_loss(trainLog{5});
