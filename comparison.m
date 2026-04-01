rng(42); 
N_list = [500, 1000, 2000, 4000, 8000];
eps_list = [0.1, 0.05, 0.01, 0.005];

% preallocate
results_time = zeros(length(N_list), length(eps_list) + 2);
results_cost = zeros(length(N_list), length(eps_list) + 2);

for i = 1:length(N_list)
    N = N_list(i);
    U = net(haltonset(2), N); 
    Z = linspace(-1, 1, N)';
    
    % Generate Data
    Y = [U(:,1).*cos(Z) - U(:,2).*sin(Z), U(:,1).*sin(Z) + U(:,2).*cos(Z)];
    C = pdist2(Y, U).^2;
    DistMatrix = sqrt(C);
    
    %% exact (matchpairs)
    tic;
    p_exact = matchpairs(C, 1);
    results_time(i, 1) = toc;
    results_cost(i, 1) = mean(DistMatrix(sub2ind(size(C), p_exact(:,1), p_exact(:,2))));

    %% greedy
    tic;
    p_greedy = zeros(N, 2);
    available_U = true(N, 1);
    C_copy = C;
    for k = 1:N
        [val, idx] = min(C_copy(k, available_U));
        find_idx = find(available_U);
        match_idx = find_idx(idx);
        
        p_greedy(k, :) = [k, match_idx];
        available_U(match_idx) = false;
    end
    results_time(i, 2) = toc;
    results_cost(i, 2) = mean(DistMatrix(sub2ind(size(C), p_greedy(:,1), p_greedy(:,2))));

    %% sinkhorn
    for j = 1:length(eps_list)
        eps = eps_list(j);
        tic;
        K = exp(-C / eps);
        u = ones(N, 1) / N; v = ones(N, 1) / N; a = ones(N, 1);
        for iter = 1:500
            denom = K' * a;
            b = v ./ denom;
            a_new = u ./ (K * b);
            if norm(a_new - a, inf) < 1e-4, break; end
            a = a_new;
        end
        P = diag(a) * K * diag(b);
        results_time(i, j+2) = toc;
        results_cost(i, j+2) = sum(sum(P .* DistMatrix));
    end
end

%% Graphing
figure('Color', 'w', 'Position', [100, 100, 1200, 500]);

labels = {'Exact (EM)', 'Greedy', '\epsilon=0.1', '\epsilon=0.05', '\epsilon=0.01', '\epsilon=0.005'};

subplot(1,2,1);
semilogy(N_list, results_time, '-o', 'LineWidth', 2);
legend(labels, 'Location', 'best');
xlabel('N (Number of Samples)'); ylabel('Time (s)');
title('Runtime vs Size of Input'); grid on;

subplot(1,2,2);
plot(N_list, results_cost, '-o', 'LineWidth', 2);
legend(labels, 'Location', 'best');
xlabel('N (Number of Samples)'); ylabel('Mean Transport Cost');
title('Mean Transport Cost vs Size of Input'); grid on;