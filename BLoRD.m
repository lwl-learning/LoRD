function [V, loss, deltaVar, b] = BLoRD(S, mu, V, opts, hp)

% data prepare
n = size(V, 1);
[loss, deltaVar, b] = deal(zeros(opts.t_max, 1));
% calculate gamma \in [-maxL, -minL]
maxL = eigs(S, 1, "largestreal");
minL = eigs(S, 1, "smallestreal");
gamma = -maxL + hp.tau * (maxL - minL);
L = svds(S + gamma * speye(n), 1, "largest");   % Lipschitz constant
V = sinkhorn_knopp(V, mu, opts);                % init V

% main loop
for iter = 1:opts.t_max
    % calculating loss
    loss(iter) = 0.5 * (sum(V .* (S * V), "all") + gamma * norm(V, "fro") ^ 2);

    % Update V
    last_V = V;
    nabla = -(S * V + gamma * V);               % gradient
    [V, b(iter)] = Dykstra(V - nabla / L, mu, opts);
    deltaVar(iter) = norm(V - last_V, "fro") / norm(last_V, "fro");

    % check terminal condition
    if deltaVar(iter) <= opts.delta_v, break; end
end

% delete redundant rows
loss(iter+1:end) = [];
deltaVar(iter+1:end) = [];
b(iter+1:end) = [];
end

