function [V, loss, deltaVar, b] = LoRD(S, mu, V, opts)

% data prepare
n = size(V, 1);
[loss, deltaVar, b] = deal(zeros(opts.t_max, 1));
S = S / sum(S, "all");              % normalize S
L = 3 / n + svds(S, 1, "largest");  % Lipschitz constant
V = sinkhorn_knopp(V, mu, opts);    % init V

% main loop
for iter = 1:opts.t_max
    % calculating loss
    loss(iter) = 0.5 * norm(S - V * V', "fro") ^ 2;

    % Update V
    last_V = V;
    nabla = V * (V' * V) - S * V;   % gradient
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

