%% generate data
rng(42); N = 2500; 
Z_val = linspace(-2, 2, N)'; 
Z = [ones(N, 1), Z_val];

scale = 0.3 + 0.4 * (Z_val + 2); 

rho = 0.95 * tanh(1.5 * Z_val); 

e1 = (rand(N, 1) - 0.5) * 2; 
e2 = (rand(N, 1) - 0.5) * 2; 

Y1 = 0.6 * Z_val + scale .* e1;
Y2 = 0.6 * Z_val + scale .* (rho .* e1 + sqrt(1 - rho.^2) .* e2);
Y = [Y1, Y2];

figure('Color', 'w', 'Position', [100, 100, 1400, 750]);

%% componentwise qr
subplot(1, 2, 1); hold on; grid on; view(35, 30);
plot3(Z_val, Y1, Y2, 'k.', 'MarkerSize', 1.5, 'Color', [0.85 0.85 0.85 0.2]);

q_levels = [0.25, 0.50, 0.75];
colors_q = [1, 0, 0; 0, 0.7, 0; 0, 0, 1];

for k = 1:length(q_levels)
    tau = q_levels(k);
    f_lp = [zeros(2, 1); tau*ones(N, 1); (1-tau)*ones(N, 1)];
    Aeq = [Z, eye(N), -eye(N)];
    lb = [-inf(2, 1); zeros(2*N, 1)];
    
    b1 = linprog(f_lp, [], [], Aeq, Y(:,1), lb, [], optimoptions('linprog','Display','none'));
    b2 = linprog(f_lp, [], [], Aeq, Y(:,2), lb, [], optimoptions('linprog','Display','none'));
    
    Y1_path = Z * b1(1:2);
    Y2_path = Z * b2(1:2);
    
    plot3(Z_val, Y1_path, Y2_path, 'Color', colors_q(k,:), 'LineWidth', 3);
    
    text(2.1, Y1_path(end), Y2_path(end), sprintf(' \\tau=%.2f', tau), ...
        'FontSize', 11, 'FontWeight', 'bold', 'Color', colors_q(k,:));
end
title('Component-wise QR', 'FontSize', 14);
xlabel('Z'); ylabel('Y_1'); zlabel('Y_2');

%% vqr
subplot(1, 2, 2); hold on; grid on; view(35, 30);
plot3(Z_val, Y1, Y2, 'k.', 'MarkerSize', 1.5, 'Color', [0.85 0.85 0.85 0.2]);

% matching
U_grid = net(haltonset(2), N); 
Y_res = Y - 0.5 * Z_val; 
C = pdist2(Y_res, U_grid).^2;
p = matchpairs(C, 1);

Z_aligned = Z_val(p(:,1)); 
Y_aligned = Y(p(:,1), :); 
U_aligned = U_grid(p(:,2), :);

z_sections = [-1.5, 0, 1.5];

for i = 1:length(z_sections)
    z_idx = abs(Z_aligned - z_sections(i)) < 0.4;
    
    for k = 1:length(q_levels)
        target_q = q_levels(k);
        u_mask = max(abs(U_aligned - 0.5), [], 2) <= (target_q / 2);
        combined_idx = z_idx & u_mask;
        
        if sum(combined_idx) > 12
            Y_slice = Y_aligned(combined_idx, :);
            h_idx = convhull(Y_slice(:,1), Y_slice(:,2));
            
            plot3(z_sections(i)*ones(length(h_idx),1), ...
                  Y_slice(h_idx,1), Y_slice(h_idx,2), ...
                  'Color', colors_q(k,:), 'LineWidth', 4);
            
            if z_sections(i) == 1.5
                text(z_sections(i), Y_slice(h_idx(1),1), Y_slice(h_idx(1),2), ...
                    sprintf(' %.0f%%', target_q*100), 'FontSize', 11, 'FontWeight', 'bold');
            end
        end
    end
end
title('VQR', 'FontSize', 14);
xlabel('Z'); ylabel('Y_1'); zlabel('Y_2');
sgtitle('Comparing Componentwise QR with VQR', 'FontSize', 18);