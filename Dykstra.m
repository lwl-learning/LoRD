% --- The modified Dykstra algorihtm for solving \proj_{\Omega(\mu)}(U)
function [V, iter] = Dykstra(V, mu, opts)
[maxIter, tol] = deal(opts.b_max, opts.delta_d);

[n, dV, t] = deal(size(V, 1), zeros(size(V), "like", V), 1);
factor = min(max(mu), 1 / (n * min(mu)));
for iter = 1:maxIter
    % update stepsize
    next_t = 0.5 * (1 + sqrt(4 * t ^ 2 + 1));
    lambda = 1 + (t - 1) / next_t;

    % project onto \R_{+}
    V1 = (1 - lambda) * V + lambda * max(V - dV, 0);
    dV = V1 - V + dV;   % deflection component

    % project onto \Omega_{0}(\mu)
    % This process does not require an deflection component because \Omega_{0}(\mu) is a linear space
    temp = V1 * mu;
    V = V1 - lambda * (mean(V1, 1) + (temp - mean(temp) - 1 / n) .* mu');

    % check terminal condition
    if -min(V, [], "all") <= tol * factor, break; end
    t = next_t;
end
V = max(V, 0);
end