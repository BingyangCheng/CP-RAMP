function SE_res = run_CP_RAMP_SE(DIM, R_true, lambda_true, sigma2, rho, maxIter, tol, init_q)
    % 输入参数兼容处理
    if nargin < 8, init_q = 1e-2; end
    if nargin < 7, tol = 1e-12; end
    if nargin < 6, maxIter = 5000; end

    N = length(DIM);

    % 支持标量广播或向量输入
    if isscalar(init_q)
        init_q = init_q * ones(N, 1);
    end
    assert(length(init_q) == N, 'init_q 长度必须等于张量模态数 N');

    % 初始化各模态重叠矩阵 qa{n} (R_true x 1)
    % 假设各 rank 分量初始重叠各向同性，符合随机初始化统计特性
    qa = cell(N, 1);
    for n = 1:N
        qa{n} = init_q(n) * ones(R_true, 1);
    end

    % 先验二阶矩 (与 lambda_true 对应)
    Xa = cell(N, 1);
    for n = 1:N
        Xa{n} = 1 ./ lambda_true;
    end

    hist_nrmse_db = zeros(maxIter, 1);

    for it = 1:maxIter
        % 1. 计算全局先验功率与干涉方差
        prod_Xa = prod(cat(2, Xa{:}), 2);      % R_true x 1
        prod_qa = prod(cat(2, qa{:}), 2);      % R_true x 1
        Xz = sum(prod_Xa);                     % 标量：总先验功率
        V  = sum(prod_Xa - prod_qa);           % 标量：干涉方差 (MSE)

        % 2. 更新各模态重叠
        qa_new = cell(N, 1);
        for n = 1:N
            idx = [1:n-1, n+1:N];
            if isempty(idx)
                prod_qa_excl = ones(R_true, 1);
                prod_dim_excl = 1;
            else
                prod_qa_excl = prod(cat(2, qa{idx}), 2);
                prod_dim_excl = prod(DIM(idx));
            end

            % 有效信噪比与重叠更新 (匹配您的 AMP 缩放逻辑)
            Sigma_n = (rho * prod_dim_excl / (sigma2 + V + 1e-12)) * prod_qa_excl;
            qa_new{n} = Sigma_n ...
                ./ (lambda_true .* (lambda_true + Sigma_n));
        end

        % 3. 收敛检查
        max_diff = 0;
        for n = 1:N
            max_diff = max(max_diff, max(abs(qa_new{n} - qa{n})));
        end
        qa = qa_new;

        % 4. 计算张量级重叠与预测 NRMSE
        S   = sum(prod(cat(2, qa{:}), 2));  % 估计信号功率 = Xz - V
        qz  = S;
        V   = Xz - qz;
        mse = V;                            % 理论 MSE
        hist_nrmse_db(it) = 20 * log10(sqrt(mse / Xz));

        if max_diff < tol && it>=40
            break;
        end
    end

    % 输出封装
    SE_res.nrmse_db  = hist_nrmse_db(1:it);
    SE_res.iters     = it;
    SE_res.converged = (max_diff < tol);
    SE_res.qa        = qa;
    SE_res.Xz        = Xz;
    SE_res.V         = V;
    SE_res.qz        = S;
end
