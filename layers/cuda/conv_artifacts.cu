__device__ void cross_correlation(
	const float *const input,
	const float *const kernel,
	float *output,
	const int H,
	const int W)
{
	const int H_out = H - (KERNEL_HEIGHT - 1);
	const int W_out = W - (KERNEL_WIDTH - 1);

	for (int i = 0; i < H_out; i++)
	{
		for (int j = 0; j < W_out; j++)
		{
			float acc = 0.0f;
			for (int p = 0; p < KERNEL_HEIGHT; p++)
			{
				for (int q = 0; q < KERNEL_WIDTH; q++)
				{
					const int ix = j + q;
					const int iy = i + p;
					const int row = iy * W;
					acc += input[row + ix] * kernel[(p * KERNEL_WIDTH) + q];
				}
			}
			output[i * W_out + j] += acc;
		}
	}
}

__device__ void conv2d(
	const float *const input,
	const float *const weights,
	float *output,
	const int N,
	const int C_in,
	const int H,
	const int W,
	const int C_out)
{
	const int H_out = H - (KERNEL_HEIGHT - 1);
	const int W_out = W - (KERNEL_WIDTH - 1);
	const int feature_map_size = W_out * H_out;
	for (int i = 0; i < N; i++)
	{
		const int image_addr = i * C_in * H * W;
		for (int j = 0; j < C_out; j++)
		{
			const int output_channel_addr = j * feature_map_size;
			const int feature_map_addr = i * C_out * feature_map_size;
			float *out_ij = output + feature_map_addr + output_channel_addr;
			for (int k = 0; k < C_in; k++)
			{
				const int channel_addr = k * W * H;
				const float *const input_ik = input + image_addr + channel_addr;

				const int kernel_addr = k * KERNEL_WIDTH * KERNEL_HEIGHT;
				const int weight_addr = j * C_in * KERNEL_WIDTH * KERNEL_HEIGHT;

				const float *const weight_jk =
					weights + weight_addr + kernel_addr;
				cross_correlation(input_ik, weight_jk, out_ij, H, W);
			}
		}
	}
}

__device__ void conv2d_inline(
	const float *const input,
	const float *const weights,
	float *output,
	const int N,
	const int C_in,
	const int H,
	const int W,
	const int C_out)
{
	const int H_out = H - (KERNEL_HEIGHT - 1);
	const int W_out = W - (KERNEL_WIDTH - 1);
	const int feature_map_size = W_out * H_out;
	for (int i = 0; i < N; i++)
	{
		const int image_addr = i * C_in * H * W;
		for (int j = 0; j < C_out; j++)
		{
			const int output_channel_addr = j * feature_map_size;
			const int feature_map_addr = i * C_out * feature_map_size;
			float *out_ij = output + feature_map_addr + output_channel_addr;
			for (int k = 0; k < C_in; k++)
			{
				const int channel_addr = k * W * H;
				const float *const input_ik = input + image_addr + channel_addr;

				const int kernel_addr = k * KERNEL_WIDTH * KERNEL_HEIGHT;
				const int weight_addr = j * C_in * KERNEL_WIDTH * KERNEL_HEIGHT;

				const float *const weight_jk =
					weights + weight_addr + kernel_addr;

				for (int y = 0; y < H_out; y++)
				{
					for (int x = 0; x < W_out; x++)
					{
						float acc = 0.0f;
						for (int p = 0; p < KERNEL_HEIGHT; p++)
						{
							for (int q = 0; q < KERNEL_WIDTH; q++)
							{
								const int ix = x + q;
								const int iy = y + p;
								const int row = iy * W;
								acc += input_ik[row + ix] *
									   weight_jk[(p * KERNEL_WIDTH) + q];
							}
						}
						out_ij[y * W_out + x] += acc;
					}
				}
			}
		}
	}
}