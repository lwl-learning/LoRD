function [V, loss, deltaVar] = DCD(S, V, alpha, opts)

% data prepare
n = size(V, 1);
[row, col] = find(S);
[loss, deltaVar] = deal(zeros(opts.t_max, 3), zeros(opts.t_max, 1));

% main loop
for iter = 1:opts.t_max
    s = sum(V, 1) + eps;
    Vs = V ./ s;
    val = 1 ./ sum(Vs(row, :) .* V(col, :), 2);
    invA = sparse(row, col, val, n, n, length(row));   % invA denotes 1 ./ A

    % calculating loss
    loss(iter, 1) = sum(S .* spfun(@log, invA), "all", "omitnan");
    loss(iter, 2) = -(alpha - 1) * sum(spfun(@log, V), "all", "omitnan");

    % Update V
    ZV = (S .* invA) * V;
    nabla_neg = 2 * ZV ./ s + alpha ./ (V + eps);
    nabla_pos = sum(V .* ZV, 1) ./ (s .^ 2) + 1 ./ (V + eps) + eps;
    a = sum(V ./ nabla_pos, 2);
    b = sum(V .* nabla_neg ./ nabla_pos, 2);

    loss(iter, 3) = ((b - 1) ./ a)' * (sum(V, 2) - 1);  % Lagrangian penalty term
    next_V = V .* (nabla_neg .* a + 1) ./ (nabla_pos .* a + b + eps);
    [V, deltaVar(iter)] = deal(next_V, norm(V - next_V, "fro") / norm(V, "fro"));

    % check terminal condition
    if deltaVar(iter) <= opts.delta_v, break; end
end

% delete redundant rows
loss(iter+1:end) = [];
deltaVar(iter+1:end) = [];
end

