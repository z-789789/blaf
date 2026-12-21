import torch
from models.BLAF import Model

if __name__ == "__main__":
    from logger import logger
    from timeit import default_timer

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = Model(
        num_channels_pos_emb=20,
        num_latents=256, 
        num_channels_input_enc=16, 
        num_channels_per_head_enc=8, 
        num_heads_enc=2, 
        depth_enc=2,
        num_channels_input_dec=16, 
        num_channels_per_head_dec=16, 
        num_heads_dec=1, 
        dropout=0.
    ).to(device)


    from dataloader_airfoil import Dataset_test, Dataset_train_batch
    from metrics_torch import R2score, L2_relative_error as L2RE


    dataset_train_batch = Dataset_train_batch()
    dataset_test = Dataset_test()

    dataloader_train = torch.utils.data.DataLoader(dataset=dataset_train_batch, batch_size=None)#, pin_memory=True)
    dataloader_test = torch.utils.data.DataLoader(dataset=dataset_test, batch_size=1, num_workers=0)


    EPOCHS = 2000+1 
    loss_func = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1.e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)

    max_R2 = 0.9
    for epoch in range(EPOCHS):

        t0 = default_timer()

        model.train()
        train_loss = []
        for sensor_values, coords, field_values in dataloader_train:
            sensor_values, coords, field_values = sensor_values.float().to(device), coords.float().to(device), field_values.float().to(device)

            model.zero_grad()
            predicted_field_values = model(sensor_values, coords)
            loss = loss_func(predicted_field_values, field_values)
            loss.backward()
            optimizer.step()

            train_loss.append(loss.item())

        scheduler.step()
        train_loss = torch.mean(torch.tensor(train_loss))

        t = default_timer() - t0

        if epoch % 10 == 0:
            model.eval()
            test_loss = []
            test_R2, test_L2 = [], []
            for sensor_values, coords, field_values in dataloader_test:
                sensor_values, coords, field_values = sensor_values.float().to(device), coords.float().to(device), field_values.float().to(device)
                predicted_field_values = model(sensor_values, coords)

                value_R2 = R2score(predicted_field_values.detach().flatten(), field_values.flatten())
                value_L2 = L2RE(predicted_field_values.detach().flatten(), field_values.flatten())
                loss = loss_func(predicted_field_values.detach().flatten(), field_values.flatten())

                test_R2.append(value_R2.item())
                test_L2.append(value_L2.item())
                test_loss.append(loss.item())
            
            test_R2 = torch.mean(torch.tensor(test_R2))
            test_L2 = torch.mean(torch.tensor(test_L2))
            test_loss = torch.mean(torch.tensor(test_loss))
            
            logger.info(f'epoch, {epoch}, train_loss, {train_loss}, test_loss, {test_loss}, test_R2, {test_R2}, test_L2, {test_L2}, time, {t}')

            if max_R2 < test_R2:
                max_R2 = test_R2
                torch.save(model.state_dict(), 'best.pt')
        else:
            logger.info(f'epoch, {epoch}, train_loss, {train_loss}, test_loss, , test_R2, , test_L2, , time, {t}')
    torch.save(model.state_dict(), 'final.pt')

